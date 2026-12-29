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
 *
 * A step program over several slots makes one call for all of them (`entry_rows`, ADR-003): row r
 * is row r % entry_rows of the window of entry r / entry_rows, at that entry's position, in that
 * entry's KV rows and keys. Every kernel here finds a row's entry through `per`, and the bits of a
 * row do not depend on the other entries (tests/batch.rs).
 *
 * A slot record with a page table (ADR-017 §4) says where a position's record lies, and nothing else:
 * positions, `sel` and every sum are as without one, whichever pages the table names (tests/paged.rs).
 * Three places make an address of a position, and each asks `spk_kv_row`: the append, the scan's item,
 * which lies inside one page, and K12's chunk.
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
  const uint16_t* q_norm;   /* weight[d] */
  const uint16_t* k_norm;   /* weight[idim] */
  const uint16_t* q_bias;   /* bias[d]: behind its weight, or d + idim after it (PACKED_NORMS) */
  const uint16_t* k_bias;   /* bias[idim], likewise */
  float* head_w;            /* [rows, ih] */
  uint16_t* x_ln;           /* [rows, d] */
  int32_t* sel;             /* [rows, topk] */
  const int32_t* from;      /* SPK_DSA_EXTEND: the windows' selections, [entries · window, topk] */
  float* scores;            /* [group, stride] */
  const SpkStepCtl* ctl;    /* entry e's at e · ctl_stride */
  const SpkSlotView* slot;  /* entry e's at e · slot_stride */
  uint64_t ctl_stride, slot_stride;
  uint64_t start_position;
  float hs;
  uint32_t per;             /* rows of an entry; kOneEntry when the call is one entry */
  uint32_t rows, kv_layer, topk, from_ctl, commit, qh, hd, ih, idim, d;
  uint32_t stride, first, group;
  uint32_t span;           /* positions a scan block takes at a time */
  uint32_t window;         /* SPK_DSA_EXTEND: rows of an entry in `from` */
};

/* `per` of a call that is one entry: every row r has r / per = 0 and r % per = r. */
constexpr uint32_t kOneEntry = 0xFFFFFFFFu;

/* The position of row 0 of entry e: absolute, or an offset from the step's position (0 in the
 * trunk, j − 1 in the drafter's pass j). */
__device__ __forceinline__ uint64_t dsa_base(const DsaP& p, uint32_t e) {
  return p.from_ctl ? row_at(p.ctl, p.ctl_stride, e)->position + p.start_position : p.start_position;
}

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
  const uint32_t nout = p.idim + p.ih, d = p.d, chunks = d / 64u;
  const uint32_t o = blockIdx.x * 8u + warp;
  /* The warp's weight row into L2 before the wait for the activations (common.cuh). */
  if (o < nout) spk_prefetch_l2(p.wkp + (uint64_t)o * d, (uint64_t)d * 2u, lane, 32u);
  spk_pdl_entry();
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t* w = (const uint32_t*)(p.wkp + (uint64_t)(o < nout ? o : 0u) * d) + lane;
  const uint32_t* xr = (const uint32_t*)(p.x + (uint64_t)r * d);
  for (uint32_t i = tid; i < d / 2u; i += 256u) xs[i] = xr[i];
  __syncthreads();
  if (o >= nout) return;
  /* Eight lines in flight at a time; the sums run in chunk order as before. */
  float s0 = 0.0f, s1 = 0.0f;
  for (uint32_t c0 = 0; c0 < chunks; c0 += 8u) {
    uint32_t wv[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) wv[i] = c0 + i < chunks ? __ldg(w + (c0 + i) * 32u) : 0u;
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      if (c0 + i < chunks) {
        const uint32_t xv = xs[(c0 + i) * 32u + lane];
        s0 = __fadd_rn(s0, __fmul_rn(bf16_to_f32((uint16_t)wv[i]), bf16_to_f32((uint16_t)xv)));
        s1 = __fadd_rn(s1, __fmul_rn(bf16_to_f32((uint16_t)(wv[i] >> 16)), bf16_to_f32((uint16_t)(xv >> 16))));
      }
    }
  }
  const float v = warp_add(__fadd_rn(s0, s1));
  if (lane == 0) p.scores[(uint64_t)blockIdx.y * nout + o] = v;
}

/* k_dsa_dots for a window: a block takes kDotRows rows × 8 outputs, so a weight line serves
 * kDotRows dots (one row a block read the weights from L2 once per row). Each (row, output) runs
 * k_dsa_dots's operations in its order — lane partials in chunk order, s0 + s1, the warp's tree —
 * so the keys are the same bit for bit. Shared: the rows' activations, kDotRows × d BF16. */
constexpr uint32_t kDotRows = 4; /* 5,961-token prefill: 8 rows 17.5 ms, 4: 12.0, 2: 13.2 (one row: 22.5) */
__global__ void __launch_bounds__(256) k_dsa_dots_rows(DsaP p) {
  extern __shared__ uint32_t xs[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t nout = p.idim + p.ih, d = p.d, chunks = d / 64u, hw = d / 2u;
  const uint32_t o = blockIdx.x * 8u + warp;
  if (o < nout) spk_prefetch_l2(p.wkp + (uint64_t)o * d, (uint64_t)d * 2u, lane, 32u);
  spk_pdl_entry();
  const uint32_t g0 = blockIdx.y * kDotRows, nr = min(kDotRows, p.group - g0);
  for (uint32_t i = tid; i < nr * hw; i += 256u) xs[i] = ((const uint32_t*)(p.x + (uint64_t)(p.first + g0) * d))[i];
  __syncthreads();
  if (o >= nout) return;
  const uint32_t* w = (const uint32_t*)(p.wkp + (uint64_t)o * d) + lane;
  float s0[kDotRows], s1[kDotRows];
#pragma unroll
  for (uint32_t k = 0; k < kDotRows; k++) s0[k] = s1[k] = 0.0f;
  for (uint32_t c0 = 0; c0 < chunks; c0 += 8u) {
    uint32_t wv[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) wv[i] = c0 + i < chunks ? __ldg(w + (c0 + i) * 32u) : 0u;
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      if (c0 + i < chunks) {
        const float wl = bf16_to_f32((uint16_t)wv[i]), wh = bf16_to_f32((uint16_t)(wv[i] >> 16));
#pragma unroll
        for (uint32_t k = 0; k < kDotRows; k++) {
          if (k < nr) {
            const uint32_t xv = xs[k * hw + (c0 + i) * 32u + lane];
            s0[k] = __fadd_rn(s0[k], __fmul_rn(wl, bf16_to_f32((uint16_t)xv)));
            s1[k] = __fadd_rn(s1[k], __fmul_rn(wh, bf16_to_f32((uint16_t)(xv >> 16))));
          }
        }
      }
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kDotRows; k++) {
    if (k < nr) {
      const float v = warp_add(__fadd_rn(s0[k], s1[k]));
      if (lane == 0) p.scores[(uint64_t)(g0 + k) * nout + o] = v;
    }
  }
}

/* Thread tid's share of the KV row at `pos` from its key and value elements: one scale per 128
 * elements, from the maxima of the group's four warps. */
__device__ __forceinline__ void put_kv(const DsaP& p, const SpkSlotView* sv, uint64_t pos, uint32_t tid, float ek, float ev, const float (*red)[5]) {
  const uint32_t hd = p.hd, ng = (hd + 127u) / 128u, g = tid >> 7;
  float ak = 0.0f, av = 0.0f;
  for (uint32_t w = g * 4u; w < g * 4u + 4u; w++) {
    ak = fmaxf(ak, red[w][0]);
    av = fmaxf(av, red[w][1]);
  }
  const float sk = fp8_pow2_scale(ak), svl = fp8_pow2_scale(av);
  /* The reference rejects a position past the capacity; a kernel can only decline to store. */
  if (pos >= sv->capacity_tokens || p.kv_layer >= sv->kv_layers) return;
  const uint64_t rec_at = spk_kv_row(sv, pos);
  if (rec_at >> SPK_KV_PAGE_SHIFT == SPK_KV_PAGE_UNMAPPED) return;
  uint8_t* row = (uint8_t*)sv->kv_rows[p.kv_layer] + rec_at * (uint64_t)(2u * hd + 8u * ng);
  row[tid] = f32_to_e4m3(ek / sk);
  row[hd + tid] = f32_to_e4m3(ev / svl);
  if ((tid & 127u) == 0) {
    float* sc = (float*)(row + 2u * hd);
    sc[g] = sk;
    sc[ng + g] = svl;
  }
}

/* SPK_DSA_EXTEND: one block per entry. The KV row of a drafter's pass j >= 1, and its selection: what the
 * entry's commit row selected, then the drafts' positions, in position order like any selection. */
__global__ void __launch_bounds__(256) k_dsa_extend(DsaP p) {
  spk_pdl_entry();
  __shared__ float red[8][5];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, e = blockIdx.x;
  const SpkStepCtl* ctl = row_at(p.ctl, p.ctl_stride, e);
  const uint64_t base = ctl->position;
  const uint32_t topk = p.topk, slots = topk + SPK_DSA_EXTRA, drafts = (uint32_t)p.start_position + 1u;
  const uint32_t kept = base < topk ? (uint32_t)base : topk;
  const int32_t* from = p.from + ((uint64_t)e * p.window + ctl->commit_row) * topk;
  int32_t* sel = p.sel + (uint64_t)e * slots;
  for (uint32_t i = tid; i < slots; i += 256u) sel[i] = i < kept ? from[i] : i - kept < drafts ? (int32_t)((uint32_t)base + (i - kept)) : -1;
  const uint16_t* kvs = p.qkv + ((uint64_t)e * (p.qh + 2u) + p.qh) * p.hd;
  float ek = 0.0f, ev = 0.0f;
  if (tid < p.hd) {
    ek = bf16_to_f32(kvs[tid]);
    ev = bf16_to_f32(kvs[p.hd + tid]);
  }
  const float mk = warp_max(fabsf(ek)), mv = warp_max(fabsf(ev));
  if ((tid & 31u) == 0) {
    red[warp][0] = mk;
    red[warp][1] = mv;
  }
  __syncthreads();
  if (tid < p.hd) put_kv(p, row_at(p.slot, p.slot_stride, e), base + p.start_position, tid, ek, ev, red);
}

/* K11 append: one block per row of the group. */
__global__ void __launch_bounds__(256) k_dsa_append(DsaP p) {
  spk_pdl_entry();
  __shared__ float kw[kMaxIdx];   /* the outputs of wk_wp · x: idim + ih ≤ 256 */
  __shared__ float red[8][5];   /* per warp: |k| max, |v| max, Σx, Σ(x − mean)², |key| max */
  __shared__ float stat[2];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint32_t e = r / p.per;
  const uint64_t pos = dsa_base(p, e) + r % p.per;
  const SpkSlotView* sv = row_at(p.slot, p.slot_stride, e);
  /* The reference rejects a position past the capacity; a kernel can only decline to store. */
  bool store = pos < sv->capacity_tokens && p.kv_layer < sv->kv_layers;
  /* The position's record, and nothing stored into a page that is not mapped either. */
  const uint64_t rec_at = store ? spk_kv_row(sv, pos) : 0u;
  store &= rec_at >> SPK_KV_PAGE_SHIFT != SPK_KV_PAGE_UNMAPPED;
  const uint32_t hd = p.hd, ng = (hd + 127u) / 128u, d = p.d;
  const uint16_t* xr = p.x + (uint64_t)r * d;
  const uint16_t* kvs = p.qkv + (uint64_t)r * (p.qh + 2u) * hd + (uint64_t)p.qh * hd;

  /* The thread's values of x (every 256th), kXs in flight at a time; all of them at once, and only
   * once, when d ≤ 256 · kXs. */
  constexpr uint32_t kXs = 12u;
  float xv[kXs];
  uint32_t have = 0xFFFFFFFFu;
  auto load_x = [&](uint32_t b) {
    if (b == have) return;
    have = b;
#pragma unroll
    for (uint32_t i = 0; i < kXs; i++) xv[i] = b + i * 256u + tid < d ? bf16_to_f32(xr[b + i * 256u + tid]) : 0.0f;
  };

  /* Phase A: group maxima of the key and value, wk_wp · x, Σx. */
  float ek = 0.0f, ev = 0.0f;
  if (tid < hd) {
    ek = bf16_to_f32(kvs[tid]);
    ev = bf16_to_f32(kvs[hd + tid]);
  }
  {
    const float mk = warp_max(fabsf(ek)), mv = warp_max(fabsf(ev));
    float sx = 0.0f;
    for (uint32_t b = 0; b < d; b += kXs * 256u) {
      load_x(b);
#pragma unroll
      for (uint32_t i = 0; i < kXs; i++)
        if (b + i * 256u + tid < d) sx = __fadd_rn(sx, xv[i]);
    }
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
      uint8_t* row = (uint8_t*)sv->kv_rows[p.kv_layer] + rec_at * (uint64_t)(2u * hd + 8u * ng);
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
    /* In element order, eight loads at a time. */
    float sum = 0.0f, var = 0.0f, mean = 0.0f;
    for (uint32_t pass = 0; pass < 2u; pass++) {
      for (uint32_t i0 = 0; i0 < p.idim; i0 += 8u) {
        float v[8];
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) v[i] = i0 + i < p.idim ? kw[i0 + i] : 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) {
          if (i0 + i >= p.idim) continue;
          if (pass == 0u) {
            sum = __fadd_rn(sum, v[i]);
          } else {
            const float dl = __fsub_rn(v[i], mean);
            var = __fadd_rn(var, __fmul_rn(dl, dl));
          }
        }
      }
      if (pass == 0u) mean = sum / (float)p.idim;
    }
    stat[0] = mean;
    stat[1] = 1.0f / sqrtf(__fadd_rn(var / (float)p.idim, 1e-6f));
  }
  float xmean = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) xmean = __fadd_rn(xmean, red[w][2]);
  xmean = xmean / (float)d;
  {
    float sq = 0.0f;
    for (uint32_t b = 0; b < d; b += kXs * 256u) {
      load_x(b);
#pragma unroll
      for (uint32_t i = 0; i < kXs; i++) {
        const float dl = __fsub_rn(xv[i], xmean);
        if (b + i * 256u + tid < d) sq = __fmaf_rn(dl, dl, sq);
      }
    }
    sq = warp_add(sq);
    if (lane == 0) red[warp][3] = sq;
  }
  if (tid >= p.idim && tid < p.idim + p.ih) p.head_w[(uint64_t)r * p.ih + (tid - p.idim)] = __fmul_rn(kw[tid], p.hs);
  __syncthreads();

  /* Phase C: the key before quantisation; x_ln. */
  float key = 0.0f;
  if (tid < p.idim)
    key = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(kw[tid], stat[0]), stat[1]), bf16_to_f32(p.k_norm[tid])), bf16_to_f32(p.k_bias[tid]));
  {
    const float mk = warp_max(fabsf(key));
    if (lane == 0) red[warp][4] = mk;
  }
  {
    float xvar = 0.0f;
    for (uint32_t w = 0; w < 8u; w++) xvar = __fadd_rn(xvar, red[w][3]);
    const float rinv = 1.0f / sqrtf(__fadd_rn(xvar / (float)d, 1e-6f));
    uint16_t* o = p.x_ln + (uint64_t)r * d;
    for (uint32_t b = 0; b < d; b += kXs * 256u) {
      load_x(b);
      uint16_t qn[kXs], qb[kXs];
#pragma unroll
      for (uint32_t i = 0; i < kXs; i++) {
        const uint32_t at = b + i * 256u + tid;
        qn[i] = at < d ? p.q_norm[at] : (uint16_t)0;
        qb[i] = at < d ? p.q_bias[at] : (uint16_t)0;
      }
#pragma unroll
      for (uint32_t i = 0; i < kXs; i++) {
        const uint32_t at = b + i * 256u + tid;
        if (at < d) o[at] = f32_to_bf16(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xv[i], xmean), rinv), bf16_to_f32(qn[i])), bf16_to_f32(qb[i])));
      }
    }
  }
  __syncthreads();

  /* Phase D: the indexer key. */
  if (tid < p.idim && store) {
    float amax = 0.0f;
    for (uint32_t w = 0; w < 8u; w++) amax = fmaxf(amax, red[w][4]);
    const float s = fp8_pow2_scale(amax);
    uint8_t* rec = (uint8_t*)sv->index_keys[p.kv_layer] + rec_at * (uint64_t)(p.idim + 4u);
    rec[tid] = f32_to_e4m3(key / s);
    if (tid == 0) *(float*)(rec + p.idim) = s;
  }
}

/* K11 top-k, scoring: score[row, s] = Σ_h w'[h] · relu(q_idx[h] · key[s]) for every visible
 * position of the rows of this group that select (more than topk positions visible). Blocks take
 * (R rows, `span` positions) items in turn, so the grid does not depend on the context length,
 * which the launcher cannot read. An item's key records are contiguous: the block copies them into
 * shared memory with whole-line loads (M1_NOTES.md §5.2) and each thread scores its position for
 * the R rows from there, in the reference's order for each (row, head). Neighbouring rows of an
 * entry see the same keys, so a copy serves R rows, and a thread keeps R · heads independent sums:
 * one chain per thread left the scan bound by the latency of its adds. In a batch every entry has
 * as many items as the one furthest on; those past an entry's own keys are skipped.
 *
 * The reference adds q · (code · scale). A product of a BF16 value and an E4M3 code is exact in
 * FP32, so it can be fused into its sum, and the key's scale is a power of two, so it can wait for
 * the finished sum: both give the reference's bits as long as nothing leaves the normal range of
 * FP32. The codes are decoded in pairs, to FP16, which holds every E4M3 value.
 *
 * Shared: keys[span][idim + 4] | q[R][heads][idim] | w'[R][heads]. */
constexpr uint32_t kScanLines = 17; /* a warp's lines in flight: 256 records of 132 bytes are two rounds */

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t codes) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)codes));
  return h;
}
__device__ __forceinline__ float f16_lo(uint32_t h) { return __half2float(__ushort_as_half((uint16_t)(h & 0xFFFFu))); }
__device__ __forceinline__ float f16_hi(uint32_t h) { return __half2float(__ushort_as_half((uint16_t)(h >> 16))); }

template <uint32_t R>
__global__ void __launch_bounds__(256, R < 4 ? 4 : 2) k_dsa_scan(DsaP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t keysm[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  /* A batch is one group (p.first = 0). */
  const uint32_t r0 = p.commit ? p.ctl->commit_row : p.first, nrows = p.commit ? 1u : p.group;
  if (r0 >= p.rows) return;
  const uint32_t ikb = p.idim + 4u, span = p.span, ih = p.ih, idim = p.idim;
  float* q = (float*)(keysm + span * (ikb / 4u));
  float* hw = q + R * ih * idim;
  const uint32_t own = p.per < nrows ? p.per : nrows, ne = nrows / own, nq = (own + R - 1u) / R;
  uint64_t far = 0u;
  /* Only visit live entries. Keep the 16 base addresses out of the scan's register set. */
#pragma unroll 1
  for (uint32_t e = 0; e < ne; e++) {
    const uint64_t b = dsa_base(p, e);
    far = b > far ? b : far;
  }
  const uint64_t chunks = (far + r0 + own + span - 1u) / span;
  uint32_t staged = 0xFFFFFFFFu;
  for (uint64_t item = blockIdx.x; item < (uint64_t)(ne * nq) * chunks; item += gridDim.x) {
    const uint32_t g = (uint32_t)(item / chunks), e = g / nq, in = (g % nq) * R;
    const uint64_t c0 = (item % chunks) * span;
    const uint32_t ra = r0 + e * own + in, nr = own - in < R ? own - in : R;
    const SpkSlotView* sv = row_at(p.slot, p.slot_stride, e);
    const uint64_t cap = sv->capacity_tokens;
    /* Positions the item's first row sees, in 64 bits from the start (a 32-bit row index added to
     * the base trips the uniform-LEA tripwire of build.rs). */
    const uint64_t vis0 = dsa_base(p, e) + (uint64_t)r0 + (uint64_t)in + 1u;
    /* Rows of the item that score positions of this span; the last one sees the most. */
    uint32_t live = 0u;
#pragma unroll
    for (uint32_t k = 0; k < R; k++) {
      const uint64_t visible = vis0 + k;
      if (k < nr && ra + k < p.rows && visible > p.topk && visible <= p.stride && visible <= cap && c0 < visible) live |= 1u << k;
    }
    if (live == 0u) continue;
    const uint64_t vmax = vis0 + (31u - __clz(live));
    if (g != staged) {
      for (uint32_t i = tid; i < R * ih * idim; i += 256u) {
        const uint32_t k = i / (ih * idim);
        q[i] = k < nr ? bf16_to_f32(p.q_idx[(uint64_t)(ra + k) * ih * idim + i % (ih * idim)]) : 0.0f;
      }
      if (tid < nr * ih) hw[tid] = p.head_w[(uint64_t)ra * ih + tid];
      staged = g;
    }
    /* The item's key records, line by line; the copy starts the first record at offset 0. An item lies
     * inside one page (the launcher checks that a page is whole spans), so its records are one run from
     * the record of its first position. */
    const uint8_t* keys = (const uint8_t*)sv->index_keys[p.kv_layer];
    const uint64_t k0 = spk_kv_row(sv, c0);
    if (k0 >> SPK_KV_PAGE_SHIFT == SPK_KV_PAGE_UNMAPPED) {
      /* Of a page that is not mapped nothing is read: its positions score below every number. */
#pragma unroll
      for (uint32_t k = 0; k < R; k++)
        if (((live >> k) & 1u) && tid < span && c0 + tid < vis0 + k) p.scores[(uint64_t)(ra + k - r0) * p.stride + c0 + tid] = -INFINITY;
      continue;
    }
    const uint32_t n = vmax - c0 < span ? (uint32_t)(vmax - c0) : span, bytes = n * ikb;
    const uintptr_t a = (uintptr_t)(keys + k0 * ikb), a0 = a & ~(uintptr_t)127u;
    const uint32_t o = (uint32_t)(a - a0), nl = (o + bytes + 127u) >> 7;
    for (uint32_t l0 = warp; l0 < nl; l0 += 8u * kScanLines) {
      uint32_t w[kScanLines];
#pragma unroll
      for (uint32_t i = 0; i < kScanLines; i++) w[i] = l0 + 8u * i < nl ? ((const uint32_t*)a0)[(l0 + 8u * i) * 32u + lane] : 0u;
#pragma unroll
      for (uint32_t i = 0; i < kScanLines; i++) {
        /* Past the last line `at` is past the records as well. */
        const int32_t at = (int32_t)((l0 + 8u * i) * 128u + lane * 4u) - (int32_t)o;
        if (at >= 0 && (uint32_t)at < bytes) keysm[at >> 2] = w[i];
      }
    }
    __syncthreads();
    if (tid < n) {
      const uint32_t* rec = keysm + tid * (ikb / 4u);
      float acc[R][kMaxIdxHeads];
#pragma unroll
      for (uint32_t k = 0; k < R; k++)
#pragma unroll
        for (uint32_t h = 0; h < kMaxIdxHeads; h++) acc[k][h] = 0.0f;
      for (uint32_t i = 0; i < idim; i += 4u) {
        const uint32_t w = rec[i / 4u], lo = e4m3x2_to_f16x2(w & 0xFFFFu), hi = e4m3x2_to_f16x2(w >> 16);
        const float kv[4] = {f16_lo(lo), f16_hi(lo), f16_lo(hi), f16_hi(hi)};
#pragma unroll
        for (uint32_t k = 0; k < R; k++) {
#pragma unroll
          for (uint32_t h = 0; h < kMaxIdxHeads; h++) {
            if (h < ih) {
              const float4 qv = *(const float4*)(q + (k * ih + h) * idim + i);
              acc[k][h] = __fmaf_rn(qv.x, kv[0], acc[k][h]);
              acc[k][h] = __fmaf_rn(qv.y, kv[1], acc[k][h]);
              acc[k][h] = __fmaf_rn(qv.z, kv[2], acc[k][h]);
              acc[k][h] = __fmaf_rn(qv.w, kv[3], acc[k][h]);
            }
          }
        }
      }
      const float sc = __uint_as_float(rec[idim / 4u]);
#pragma unroll
      for (uint32_t k = 0; k < R; k++) {
        if (!((live >> k) & 1u) || c0 + tid >= vis0 + k) continue;
        float score = 0.0f;
        /* Heads unrolled: a loop bound only known at run time put acc in local memory. */
#pragma unroll
        for (uint32_t h = 0; h < kMaxIdxHeads; h++)
          if (h < ih) score = __fadd_rn(score, __fmul_rn(hw[k * ih + h], fmaxf(__fmul_rn(acc[k][h], sc), 0.0f)));
        p.scores[(uint64_t)(ra + k - r0) * p.stride + c0 + tid] = score;
      }
    }
    __syncthreads();
  }
}

/* K11 top-k, scoring for the rows of a prefill pass: the scores of k_dsa_scan bit for bit, at three times
 * the rate. There a thread reads the query of each of its rows from shared memory for every position it
 * scores, 16 bytes for four multiply-adds, and those reads are what the scan waits for. Here a thread takes
 * a tile of kTileRows rows by kTilePos positions: a value of a query goes into 8 multiply-adds, one of a key
 * into 16, and each of the thread's 128 sums still takes its products in the order of the dimensions.
 *
 * An item is kScanRows rows by a span of positions: warp w has rows 4w … 4w + 3, lane l the positions
 * l + 32j. The keys are decoded once, on their way into shared memory, to BF16, which holds every E4M3 value.
 * For rows of one entry whose positions the host knows, with kTileHeads heads of kTileDim (the launcher
 * checks this).
 *
 * Shared: keys[kTileDim / 8][span + 1][8], a cell being 8 dimensions of a position | q[rows · heads][kTileDim] |
 * w'[rows][heads] | the keys' scales [span]. The cell that pads a line of cells puts the parts of a record in
 * different banks. */
constexpr uint32_t kScanRows = 32, kTileRows = 4, kTilePos = 8, kTileHeads = 4, kTileDim = 128, kTileSpan = 256;
constexpr uint32_t kKeyPitch = (kTileSpan + 1u) * 4u; /* words of a cell row */
constexpr uint32_t kScanRowsSmem = 4u * (kTileDim / 8u * kKeyPitch + kScanRows * kTileHeads * (kTileDim / 2u + 1u) + kTileSpan);

/* Two E4M3 codes as a BF16 pair, exactly: the upper halves of their FP32 values. */
__device__ __forceinline__ uint32_t e4m3x2_as_bf16x2(uint32_t codes) {
  const uint32_t h = e4m3x2_to_f16x2(codes);
  return __byte_perm(__float_as_uint(f16_lo(h)), __float_as_uint(f16_hi(h)), 0x7632);
}

__global__ void __launch_bounds__(256, 1) k_dsa_scan_rows(DsaP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t keysm[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  uint32_t* qs = keysm + kTileDim / 8u * kKeyPitch;
  float* hw = (float*)(qs + kScanRows * kTileHeads * (kTileDim / 2u));
  float* scale = hw + kScanRows * kTileHeads;
  constexpr uint32_t ikb = kTileDim + 4u;
  const uint32_t nq = (p.group + kScanRows - 1u) / kScanRows;
  const uint64_t base = p.start_position + (uint64_t)p.first;
  const uint64_t chunks = (base + p.group + kTileSpan - 1u) / kTileSpan;
  const SpkSlotView* sv = p.slot;
  /* A row that sees more positions than the slot or the scratch holds scores nothing, and no key past them is read. */
  const uint64_t most = sv->capacity_tokens < p.stride ? sv->capacity_tokens : (uint64_t)p.stride;
  uint32_t staged = 0xFFFFFFFFu;
  for (uint64_t item = blockIdx.x; item < (uint64_t)nq * chunks; item += gridDim.x) {
    const uint32_t g = (uint32_t)(item / chunks), in = g * kScanRows;
    const uint64_t c0 = (item % chunks) * kTileSpan;
    /* Positions the item's first row and the warp's first row see. A row scores when it sees more than topk. */
    const uint64_t vis0 = base + (uint64_t)in + 1u, visw = vis0 + warp * kTileRows;
    const uint32_t rows = min(kScanRows, p.group - in);
    const uint64_t vlast = vis0 + rows - 1u, vmax = vlast < most ? vlast : most;
    if (vis0 > most || vmax <= p.topk || c0 >= vmax) continue;
    const uint32_t ra = p.first + in;
    if (g != staged) {
      const uint32_t words = rows * kTileHeads * (kTileDim / 2u);
      const uint32_t* from = (const uint32_t*)(p.q_idx + (uint64_t)ra * (kTileHeads * kTileDim));
      for (uint32_t i = tid; i < words; i += 256u * 8u) {
        uint32_t w[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) w[j] = i + 256u * j < words ? from[i + 256u * j] : 0u;
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++)
          if (i + 256u * j < words) qs[i + 256u * j] = w[j];
      }
      if (tid < rows * kTileHeads) hw[tid] = p.head_w[(uint64_t)ra * kTileHeads + tid];
      staged = g;
    }
    const uint64_t k0 = spk_kv_row(sv, c0);
    const bool mapped = k0 >> SPK_KV_PAGE_SHIFT != SPK_KV_PAGE_UNMAPPED;
    const uint32_t n = vmax - c0 < kTileSpan ? (uint32_t)(vmax - c0) : kTileSpan, bytes = n * ikb;
    if (mapped) {
      const uintptr_t a = (uintptr_t)((const uint8_t*)sv->index_keys[p.kv_layer] + k0 * ikb), a0 = a & ~(uintptr_t)127u;
      const uint32_t o = (uint32_t)(a - a0), nl = (o + bytes + 127u) >> 7;
      for (uint32_t l0 = warp; l0 < nl; l0 += 8u * kScanLines) {
        uint32_t w[kScanLines];
#pragma unroll
        for (uint32_t i = 0; i < kScanLines; i++) w[i] = l0 + 8u * i < nl ? ((const uint32_t*)a0)[(l0 + 8u * i) * 32u + lane] : 0u;
#pragma unroll
        for (uint32_t i = 0; i < kScanLines; i++) {
          const int32_t at = (int32_t)((l0 + 8u * i) * 128u + lane * 4u) - (int32_t)o;
          if (at < 0 || (uint32_t)at >= bytes) continue;
          const uint32_t word = (uint32_t)at >> 2, r = word / 33u, d = word % 33u;
          if (d == 32u) {
            scale[r] = __uint_as_float(w[i]);
          } else {
            uint32_t* cell = keysm + (d >> 1) * kKeyPitch + r * 4u + (d & 1u) * 2u;
            *(uint2*)cell = make_uint2(e4m3x2_as_bf16x2(w[i] & 0xFFFFu), e4m3x2_as_bf16x2(w[i] >> 16));
          }
        }
      }
    }
    __syncthreads();
    const uint32_t wr = warp * kTileRows;
    if (wr < rows) {
      float acc[kTileRows * kTileHeads][kTilePos];
#pragma unroll
      for (uint32_t v = 0; v < kTileRows * kTileHeads; v++)
#pragma unroll
        for (uint32_t j = 0; j < kTilePos; j++) acc[v][j] = 0.0f;
      const uint32_t* qw = qs + wr * kTileHeads * (kTileDim / 2u);
      if (mapped) {
        for (uint32_t d = 0; d < kTileDim / 2u; d++) { /* two dimensions, a word of a query and of a key */
          const uint32_t* kw = keysm + (d >> 2) * kKeyPitch + lane * 4u + (d & 3u);
          float k[2][kTilePos], q[2][kTileRows * kTileHeads];
#pragma unroll
          for (uint32_t j = 0; j < kTilePos; j++) {
            const uint32_t w = kw[j * 128u];
            k[0][j] = __uint_as_float(w << 16);
            k[1][j] = __uint_as_float(w & 0xFFFF0000u);
          }
#pragma unroll
          for (uint32_t v = 0; v < kTileRows * kTileHeads; v++) {
            const uint32_t w = qw[v * (kTileDim / 2u) + d];
            q[0][v] = __uint_as_float(w << 16);
            q[1][v] = __uint_as_float(w & 0xFFFF0000u);
          }
#pragma unroll
          for (uint32_t t = 0; t < 2u; t++)
#pragma unroll
            for (uint32_t v = 0; v < kTileRows * kTileHeads; v++)
#pragma unroll
              for (uint32_t j = 0; j < kTilePos; j++) acc[v][j] = __fmaf_rn(q[t][v], k[t][j], acc[v][j]);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kTileRows; k++) {
        const uint64_t seen = visw + k;
        if (wr + k >= rows || seen <= p.topk || seen > most) continue;
        float* to = p.scores + (uint64_t)(in + wr + k) * p.stride + c0;
#pragma unroll
        for (uint32_t j = 0; j < kTilePos; j++) {
          const uint32_t s = lane + 32u * j;
          if (c0 + s >= seen) continue;
          float score = 0.0f;
#pragma unroll
          for (uint32_t h = 0; h < kTileHeads; h++) score = __fadd_rn(score, __fmul_rn(hw[(wr + k) * kTileHeads + h], fmaxf(__fmul_rn(acc[k * kTileHeads + h][j], scale[s]), 0.0f)));
          to[s] = mapped ? score : -INFINITY;
        }
      }
    }
    __syncthreads();
  }
}

/* K11 top-k, scan for a step: the scores of k_dsa_scan, bit for bit, for the few rows of up to 16 windows, with
 * kTileHeads heads of kTileDim (the launcher checks both). That these are constants is most of its gain: k_dsa_scan, which takes
 * them at run time, has a branch a head and computes addresses for every four dimensions.
 *
 * The rows of a window, up to four, share one copy of the keys. Warp w has row w / 2 of them and half of the item's positions, a
 * lane every 32nd of those: one read of four values of q serves four positions.
 *
 * Shared: keys[span] records as in k_dsa_scan | q[rows · heads][kTileDim] | head_w[rows][heads]. Grid (blocks). */
constexpr uint32_t kStepRows = 4, kStepPos = 4;
constexpr uint32_t scan_step_smem(uint32_t rows) { return kTileSpan * (kTileDim + 4u) + rows * kTileHeads * (kTileDim + 1u) * 4u; }
static_assert(kStepRows * kTileSpan / kStepPos / 32u == 8u, "a warp for each row and each half of a span");

__global__ void __launch_bounds__(256, 2) k_dsa_scan_step(DsaP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t keysm[];
  constexpr uint32_t words = kTileDim / 4u + 1u, ikb = words * 4u;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r0 = p.commit ? p.ctl->commit_row : p.first, nrows = p.commit ? 1u : p.group;
  if (r0 >= p.rows) return;
  /* own: rows of an entry; R: of a copy, of which an entry has nq. */
  const uint32_t own = p.per < nrows ? p.per : nrows, ne = nrows / own, R = own < kStepRows ? own : kStepRows, nq = (own + R - 1u) / R;
  float* q = (float*)(keysm + kTileSpan * words);
  float* hw = q + R * kTileHeads * kTileDim;
  uint64_t far = 0u;
#pragma unroll 1
  for (uint32_t e = 0; e < ne; e++) {
    const uint64_t b = dsa_base(p, e);
    far = b > far ? b : far;
  }
  const uint64_t chunks = (far + r0 + own + kTileSpan - 1u) / kTileSpan;
  uint32_t staged = 0xFFFFFFFFu;
  for (uint64_t item = blockIdx.x; item < (uint64_t)(ne * nq) * chunks; item += gridDim.x) {
    const uint32_t g = (uint32_t)(item / chunks), e = g / nq, in = (g % nq) * R;
    const uint64_t c0 = (item % chunks) * kTileSpan;
    const uint32_t ra = r0 + e * own + in, nr = own - in < R ? own - in : R;
    const SpkSlotView* sv = row_at(p.slot, p.slot_stride, e);
    const uint64_t cap = sv->capacity_tokens;
    /* Positions the item's first row sees, 64 bits wide as in k_dsa_scan; bit k of live: row k scores some of this span. */
    const uint64_t vis0 = dsa_base(p, e) + (uint64_t)r0 + (uint64_t)in + 1u;
    uint32_t live = 0u;
#pragma unroll
    for (uint32_t k = 0; k < kStepRows; k++) {
      const uint64_t visible = vis0 + k;
      if (k < nr && ra + k < p.rows && visible > p.topk && visible <= p.stride && visible <= cap && c0 < visible) live |= 1u << k;
    }
    if (live == 0u) continue;
    const uint64_t vmax = vis0 + (31u - __clz(live));
    if (g != staged) {
      for (uint32_t i = tid; i < nr * kTileHeads * kTileDim; i += 256u) q[i] = bf16_to_f32(p.q_idx[(uint64_t)ra * (kTileHeads * kTileDim) + i]);
      if (tid < nr * kTileHeads) hw[tid] = p.head_w[(uint64_t)ra * kTileHeads + tid];
      staged = g;
    }
    /* The item's key records line by line, one run of memory as in k_dsa_scan. */
    const uint8_t* keys = (const uint8_t*)sv->index_keys[p.kv_layer];
    const uint64_t k0 = spk_kv_row(sv, c0);
    const bool mapped = k0 >> SPK_KV_PAGE_SHIFT != SPK_KV_PAGE_UNMAPPED;
    const uint32_t n = vmax - c0 < kTileSpan ? (uint32_t)(vmax - c0) : kTileSpan, bytes = n * ikb;
    if (mapped) {
      const uintptr_t a = (uintptr_t)(keys + k0 * ikb), a0 = a & ~(uintptr_t)127u;
      const uint32_t o = (uint32_t)(a - a0), nl = (o + bytes + 127u) >> 7;
      for (uint32_t l0 = warp; l0 < nl; l0 += 8u * kScanLines) {
        uint32_t w[kScanLines];
#pragma unroll
        for (uint32_t i = 0; i < kScanLines; i++) w[i] = l0 + 8u * i < nl ? ((const uint32_t*)a0)[(l0 + 8u * i) * 32u + lane] : 0u;
#pragma unroll
        for (uint32_t i = 0; i < kScanLines; i++) {
          const int32_t at = (int32_t)((l0 + 8u * i) * 128u + lane * 4u) - (int32_t)o;
          if (at >= 0 && (uint32_t)at < bytes) keysm[at >> 2] = w[i];
        }
      }
    }
    __syncthreads();
    const uint32_t k = warp >> 1, s0 = (warp & 1u) * 32u * kStepPos + lane;
    if (((live >> k) & 1u) && s0 < n) {
      const uint32_t* rec = keysm + s0 * words;
      const float* qk = q + k * kTileHeads * kTileDim;
      float acc[kTileHeads][kStepPos];
#pragma unroll
      for (uint32_t h = 0; h < kTileHeads; h++)
#pragma unroll
        for (uint32_t j = 0; j < kStepPos; j++) acc[h][j] = 0.0f;
      if (mapped)
        for (uint32_t i = 0; i < kTileDim; i += 4u) {
          float kv[kStepPos][4];
#pragma unroll
          for (uint32_t j = 0; j < kStepPos; j++) {
            const uint32_t w = rec[j * 32u * words + i / 4u], lo = e4m3x2_to_f16x2(w & 0xFFFFu), hi = e4m3x2_to_f16x2(w >> 16);
            kv[j][0] = f16_lo(lo), kv[j][1] = f16_hi(lo), kv[j][2] = f16_lo(hi), kv[j][3] = f16_hi(hi);
          }
#pragma unroll
          for (uint32_t h = 0; h < kTileHeads; h++) {
            const float4 qv = *(const float4*)(qk + h * kTileDim + i);
#pragma unroll
            for (uint32_t j = 0; j < kStepPos; j++) {
              acc[h][j] = __fmaf_rn(qv.x, kv[j][0], acc[h][j]);
              acc[h][j] = __fmaf_rn(qv.y, kv[j][1], acc[h][j]);
              acc[h][j] = __fmaf_rn(qv.z, kv[j][2], acc[h][j]);
              acc[h][j] = __fmaf_rn(qv.w, kv[j][3], acc[h][j]);
            }
          }
        }
      float* to = p.scores + (uint64_t)(ra + k - r0) * p.stride + c0;
#pragma unroll
      for (uint32_t j = 0; j < kStepPos; j++) {
        const uint32_t s = s0 + 32u * j;
        if (s >= n || c0 + s >= vis0 + k) continue;
        const float sc = __uint_as_float(rec[j * 32u * words + kTileDim / 4u]);
        float score = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < kTileHeads; h++) score = __fadd_rn(score, __fmul_rn(hw[k * kTileHeads + h], fmaxf(__fmul_rn(acc[h][j], sc), 0.0f)));
        to[s] = mapped ? score : -INFINITY; /* of a page that is not mapped nothing is read: below every number */
      }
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

constexpr uint32_t kSelWarps = 16;
/* K11 top-k, selection: one block per row. Radix select of the topk-th highest score, then a
 * compaction in position order; among equal scores at the threshold the highest positions win. */
__global__ void __launch_bounds__(kSelWarps * 32) k_dsa_select(DsaP p) {
  spk_pdl_entry();
  __shared__ uint32_t hist[256];
  __shared__ uint32_t wcnt[kSelWarps][2];
  __shared__ uint32_t pick[3];
  constexpr uint32_t T = kSelWarps * 32u;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t gr = p.commit ? 0u : blockIdx.x;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint32_t en = r / p.per;
  const uint64_t visible = dsa_base(p, en) + r % p.per + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > row_at(p.slot, p.slot_stride, en)->capacity_tokens) {
    /* Everything visible, then −1. (Past the scratch or the capacity: nothing; the reference
     * rejects such a call.) */
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += T) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }
  const float* sc = p.scores + (uint64_t)gr * p.stride;
  const uint32_t len = (uint32_t)visible;
  uint32_t prefix = 0u, need = p.topk, eq = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256u) hist[tid] = 0u;
    __syncthreads();
    for (uint32_t s0 = tid; s0 < len; s0 += 8u * T) {
      float v[8];
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++) v[i] = s0 + i * T < len ? sc[s0 + i * T] : 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++) {
        const uint32_t k = okey(v[i]);
        const bool in = s0 + i * T < len && (shift == 24 || (k >> (shift + 8)) == (prefix >> (shift + 8)));
        if (in) atomicAdd(&hist[(k >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (warp == 0) {
      /* The bucket the need-th highest score falls in, one warp over the counts from the top:
       * eight a lane, then the sums ahead of each lane. */
      uint32_t c[8], own = 0u;
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++) c[i] = hist[255u - (lane * 8u + i)];
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++) own += c[i];
      uint32_t upto = own;
#pragma unroll
      for (uint32_t o = 1; o < 32u; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, upto, o);
        if (lane >= o) upto += x;
      }
      uint32_t cum = upto - own;
      if (cum < need && upto >= need) {
        uint32_t i = 0;
        for (; i < 7u; i++) {
          if (cum + c[i] >= need) break;
          cum += c[i];
        }
        pick[0] = 255u - (lane * 8u + i);
        pick[1] = need - cum;
        pick[2] = c[i];
      }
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
  float ahead[8];
  for (uint32_t c0 = 0, ci = 0; c0 < len; c0 += T, ci++) {
    const uint32_t s = c0 + tid;
    if ((ci & 7u) == 0u) {
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++) ahead[i] = s + i * T < len ? sc[s + i * T] : 0.0f;
    }
    const float vs = ahead[0];
#pragma unroll
    for (uint32_t i = 0; i < 7u; i++) ahead[i] = ahead[i + 1u];
    const uint32_t k = s < len ? okey(vs) : 0u;
    const bool gt = s < len && k > prefix, e = s < len && k == prefix;
    const uint32_t gm = __ballot_sync(0xFFFFFFFFu, gt), em = __ballot_sync(0xFFFFFFFFu, e);
    if (lane == 0) {
      wcnt[warp][0] = (uint32_t)__popc(gm);
      wcnt[warp][1] = (uint32_t)__popc(em);
    }
    __syncthreads();
    uint32_t gb = run_gt, eb = run_eq, gall = 0u, eall = 0u;
    for (uint32_t w = 0; w < kSelWarps; w++) {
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

/* K11 top-k, selection for a step: the selection of k_dsa_select in two reads of the scores where that takes five.
 *
 * Read 1 counts the keys (okey) by their upper kSelTop bits, fine enough that the bucket the topk-th highest score falls
 * in holds few of them. Read 2 walks the positions in order: those above the bucket go to `take`, those in it to `cand`
 * with their lower bits. The threshold is then found among the candidates, and the two lists, both in position order,
 * are merged. If the bucket holds more than kSelCand positions (scores that hardly differ, ties), further reads refine it
 * by its lower bits first; when no bit is left the bucket is one value, and its highest positions win.
 *
 * Shared: hist[kSelBuckets], and in its place cand[kSelCand] {key, position} | take[topk] | the warps' counts [2] each |
 * what sel_find found [4] | the counts of the candidates [256]. */
constexpr uint32_t kSelTop = 13, kSelBuckets = 1u << kSelTop, kSelCand = kSelBuckets / 2u, kSelLines = 16;
/* Prefill 2-read select: 12-bit top histogram (4,096 buckets = 16 KiB, 2,048 candidates) and 4-line
 * unroll fit <= 64 registers and ~25.7 KiB SMEM so two 512-thread blocks stay resident per SM. */
constexpr uint32_t kSelPfTop = 12, kSelPfBuckets = 1u << kSelPfTop, kSelPfCand = kSelPfBuckets / 2u, kSelPfLines = 4;

/* The bucket the `need`-th highest key falls in, over the counts of `n` buckets, highest first: a thread sums a run of
 * them, a warp its threads, the block its warps. Leaves {bucket, need inside it, its count} in pick. */
__device__ __forceinline__ void sel_find(const uint32_t* hist, uint32_t n, uint32_t need, uint32_t* wsum, uint32_t* pick) {
  constexpr uint32_t T = kSelWarps * 32u;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, each = (n + T - 1u) / T;
  uint32_t own = 0u;
  for (uint32_t i = 0; i < each; i++) {
    const uint32_t b = tid * each + i;
    if (b < n) own += hist[n - 1u - b];
  }
  uint32_t upto = own;
#pragma unroll
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, upto, o);
    if (lane >= o) upto += x;
  }
  if (lane == 31u) wsum[warp] = upto;
  __syncthreads();
  uint32_t before = 0u;
#pragma unroll
  for (uint32_t w = 0; w < kSelWarps; w++) before += w < warp ? wsum[w] : 0u;
  uint32_t cum = before + upto - own;
  if (cum < need && cum + own >= need) {
    for (uint32_t i = 0; i < each; i++) {
      const uint32_t b = tid * each + i, c = b < n ? hist[n - 1u - b] : 0u;
      if (cum + c >= need) {
        pick[0] = n - 1u - b;
        pick[1] = need - cum;
        pick[2] = c;
        break;
      }
      cum += c;
    }
  }
  __syncthreads();
}

/* Entries of the ascending list v[0 .. n) below x. */
__device__ __forceinline__ uint32_t sel_below(const uint32_t* v, uint32_t n, uint32_t x) {
  uint32_t lo = 0u, hi = n;
  while (lo < hi) {
    const uint32_t m = (lo + hi) >> 1;
    if (v[m] < x) lo = m + 1u; else hi = m;
  }
  return lo;
}

__global__ void __launch_bounds__(kSelWarps * 32) k_dsa_select_step(DsaP p) {
  spk_pdl_entry();
  extern __shared__ __align__(8) uint32_t selsm[];
  constexpr uint32_t T = kSelWarps * 32u;
  uint32_t* const hist = selsm;
  uint2* const cand = (uint2*)selsm;
  uint32_t* const take = selsm + kSelBuckets;
  uint32_t* const wcnt = take + p.topk; /* [kSelWarps][2] */
  uint32_t* const pick = wcnt + 2u * kSelWarps;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t gr = p.commit ? 0u : blockIdx.x;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint32_t en = r / p.per;
  const uint64_t visible = dsa_base(p, en) + r % p.per + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > row_at(p.slot, p.slot_stride, en)->capacity_tokens) {
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += T) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }
  const float* sc = p.scores + (uint64_t)gr * p.stride;
  const uint32_t len = (uint32_t)visible;
  /* prefix: the bits of the threshold known so far, those above `shift`. */
  uint32_t prefix = 0u, need = p.topk, eq = 0u, shift = 32u;
  do {
    const uint32_t top = shift, bits = top < kSelTop ? top : kSelTop;
    shift = top - bits;
    for (uint32_t i = tid; i < kSelBuckets; i += T) hist[i] = 0u;
    __syncthreads();
    for (uint32_t s0 = tid; s0 < len; s0 += kSelLines * T) {
      float v[kSelLines];
#pragma unroll
      for (uint32_t i = 0; i < kSelLines; i++) v[i] = s0 + i * T < len ? sc[s0 + i * T] : 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kSelLines; i++) {
        const uint32_t k = okey(v[i]);
        if (s0 + i * T < len && (top == 32u || (k >> top) == (prefix >> top))) atomicAdd(&hist[(k >> shift) & (kSelBuckets - 1u)], 1u);
      }
    }
    __syncthreads();
    sel_find(hist, kSelBuckets, need, wcnt, pick);
    prefix |= pick[0] << shift;
    need = pick[1];
    eq = pick[2];
    __syncthreads();
  } while (shift > 0u && eq > kSelCand);

  /* The walk in position order: a window is kSelLines lines a warp, one after the other. */
  uint32_t run_gt = 0u, run_eq = 0u;
  for (uint32_t c0 = 0; c0 < len; c0 += kSelLines * T) {
    const uint32_t s = c0 + warp * kSelLines * 32u + lane;
    float v[kSelLines];
#pragma unroll
    for (uint32_t i = 0; i < kSelLines; i++) v[i] = s + i * 32u < len ? sc[s + i * 32u] : 0.0f;
    uint32_t gm[kSelLines], em[kSelLines], ng = 0u, neq = 0u;
#pragma unroll
    for (uint32_t i = 0; i < kSelLines; i++) {
      const bool in = s + i * 32u < len;
      const uint32_t k = okey(v[i]) >> shift, t = prefix >> shift;
      gm[i] = __ballot_sync(0xFFFFFFFFu, in && k > t);
      em[i] = __ballot_sync(0xFFFFFFFFu, in && k == t);
      ng += (uint32_t)__popc(gm[i]);
      neq += (uint32_t)__popc(em[i]);
    }
    if (lane == 0) {
      wcnt[warp * 2u] = ng;
      wcnt[warp * 2u + 1u] = neq;
    }
    __syncthreads();
    uint32_t gb = run_gt, eb = run_eq;
#pragma unroll
    for (uint32_t w = 0; w < kSelWarps; w++) {
      const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
      if (w < warp) gb += a, eb += b;
      run_gt += a;
      run_eq += b;
    }
    const uint32_t bit = 1u << lane, below = bit - 1u;
#pragma unroll
    for (uint32_t i = 0; i < kSelLines; i++) {
      const uint32_t at = s + i * 32u;
      if (gm[i] & bit) take[gb + (uint32_t)__popc(gm[i] & below)] = at;
      if (em[i] & bit) {
        const uint32_t j = eb + (uint32_t)__popc(em[i] & below);
        if (eq <= kSelCand) cand[j] = make_uint2(okey(v[i]), at);
        /* A bucket of one value: its `need` highest positions, straight behind what is above it. */
        else if (j >= eq - need) take[p.topk - need + (j - (eq - need))] = at;
      }
      gb += (uint32_t)__popc(gm[i]);
      eb += (uint32_t)__popc(em[i]);
    }
    __syncthreads();
  }
  const uint32_t ngt = p.topk - need; /* == run_gt */
  if (eq <= kSelCand) {
    /* The candidates' threshold: the need-th highest key among them, by the rest of the bits, 8 at a time. */
    uint32_t left = need, ceq = eq;
    uint32_t* const h = wcnt + 2u * kSelWarps + 4u; /* [256] */
    for (uint32_t top = shift; top > 0u;) {
      const uint32_t bits = top < 8u ? top : 8u, lo = top - bits;
      if (tid < 256u) h[tid] = 0u;
      __syncthreads();
      for (uint32_t i = tid; i < eq; i += T) {
        const uint32_t k = cand[i].x;
        if ((k >> top) == (prefix >> top)) atomicAdd(&h[(k >> lo) & ((1u << bits) - 1u)], 1u);
      }
      __syncthreads();
      sel_find(h, 256u, left, wcnt, pick);
      prefix |= pick[0] << lo;
      left = pick[1];
      ceq = pick[2];
      top = lo;
      __syncthreads();
    }
    /* The chosen candidates behind `take`, in order. */
    const uint32_t skip = ceq - left;
    uint32_t base = ngt, ebase = 0u;
    for (uint32_t c0 = 0; c0 < eq; c0 += T) {
      const uint32_t i = c0 + tid;
      const uint2 c = i < eq ? cand[i] : make_uint2(0u, 0u);
      const uint32_t gm = __ballot_sync(0xFFFFFFFFu, i < eq && c.x > prefix), em = __ballot_sync(0xFFFFFFFFu, i < eq && c.x == prefix);
      if (lane == 0) {
        wcnt[warp * 2u] = (uint32_t)__popc(gm);
        wcnt[warp * 2u + 1u] = (uint32_t)__popc(em);
      }
      __syncthreads();
      uint32_t gb = base, eb = ebase;
#pragma unroll
      for (uint32_t w = 0; w < kSelWarps; w++) {
        const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
        if (w < warp) gb += a, eb += b;
        base += a;
        ebase += b;
      }
      const uint32_t bit = 1u << lane, below = bit - 1u;
      gb += (uint32_t)__popc(gm & below);
      eb += (uint32_t)__popc(em & below);
      if ((gm & bit) || ((em & bit) && eb >= skip)) take[gb + (eb > skip ? eb - skip : 0u)] = c.y;
      __syncthreads();
    }
  }
  /* Two ascending lists into one: a position's place is its own index and the other list's entries below it. */
  for (uint32_t i = tid; i < p.topk; i += T) {
    const uint32_t x = take[i];
    const uint32_t at = i < ngt ? i + sel_below(take + ngt, need, x) : i - ngt + sel_below(take, ngt, x);
    sel[at] = (int32_t)x;
  }
}
/* Its shared memory; more selected positions than leave room for the rest have k_dsa_select. */
constexpr size_t sel_step_smem(uint32_t topk) { return ((size_t)kSelBuckets + topk + 2u * kSelWarps + 4u + 256u) * 4u; }
constexpr size_t sel_pf_smem(uint32_t topk) { return ((size_t)kSelPfBuckets + topk + 2u * kSelWarps + 4u + 256u) * 4u; }

/* 2-read radix select tuned for prefill: identical bit-for-bit selection to k_dsa_select and
 * k_dsa_select_step, sized for two 512-thread blocks per SM on GB10 (<= 64 regs, ~25.7 KiB SMEM). */
__global__ void __launch_bounds__(kSelWarps * 32, 2) k_dsa_select_prefill(DsaP p) {
  spk_pdl_entry();
  extern __shared__ __align__(8) uint32_t selsm[];
  constexpr uint32_t T = kSelWarps * 32u;
  uint32_t* const hist = selsm;
  uint2* const cand = (uint2*)selsm;
  uint32_t* const take = selsm + kSelPfBuckets;
  uint32_t* const wcnt = take + p.topk; /* [kSelWarps][2] */
  uint32_t* const pick = wcnt + 2u * kSelWarps;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t gr = blockIdx.x, r = p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint32_t en = r / p.per;
  const uint64_t visible = dsa_base(p, en) + r % p.per + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > row_at(p.slot, p.slot_stride, en)->capacity_tokens) {
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += T) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }
  const float* sc = p.scores + (uint64_t)gr * p.stride;
  const uint32_t len = (uint32_t)visible;
  uint32_t prefix = 0u, need = p.topk, eq = 0u, shift = 32u;
  do {
    const uint32_t top = shift, bits = top < kSelPfTop ? top : kSelPfTop;
    shift = top - bits;
    for (uint32_t i = tid; i < kSelPfBuckets; i += T) hist[i] = 0u;
    __syncthreads();
    for (uint32_t c0 = 0u; c0 < len; c0 += kSelPfLines * T) {
      const uint32_t s0 = c0 + tid;
      float v[kSelPfLines];
#pragma unroll
      for (uint32_t i = 0; i < kSelPfLines; i++) v[i] = s0 + i * T < len ? sc[s0 + i * T] : 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kSelPfLines; i++) {
        const uint32_t k = okey(v[i]);
        const bool in = s0 + i * T < len && (top == 32u || (k >> top) == (prefix >> top));
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, in);
        if (in) {
          const uint32_t bin = (k >> shift) & (kSelPfBuckets - 1u);
          const uint32_t peers = __match_any_sync(active, bin);
          if (lane == (uint32_t)__ffs(peers) - 1u) atomicAdd(&hist[bin], (uint32_t)__popc(peers));
        }
      }
    }
    __syncthreads();
    sel_find(hist, kSelPfBuckets, need, wcnt, pick);
    prefix |= pick[0] << shift;
    need = pick[1];
    eq = pick[2];
    __syncthreads();
  } while (shift > 0u && eq > kSelPfCand);

  uint32_t run_gt = 0u, run_eq = 0u;
  for (uint32_t c0 = 0; c0 < len; c0 += kSelPfLines * T) {
    const uint32_t s = c0 + warp * kSelPfLines * 32u + lane;
    float v[kSelPfLines];
#pragma unroll
    for (uint32_t i = 0; i < kSelPfLines; i++) v[i] = s + i * 32u < len ? sc[s + i * 32u] : 0.0f;
    uint32_t kv[kSelPfLines], gm[kSelPfLines], em[kSelPfLines], ng = 0u, neq = 0u;
    const uint32_t t = prefix >> shift;
#pragma unroll
    for (uint32_t i = 0; i < kSelPfLines; i++) {
      const bool in = s + i * 32u < len;
      kv[i] = in ? okey(v[i]) : 0u;
      const uint32_t k = kv[i] >> shift;
      gm[i] = __ballot_sync(0xFFFFFFFFu, in && k > t);
      em[i] = __ballot_sync(0xFFFFFFFFu, in && k == t);
      ng += (uint32_t)__popc(gm[i]);
      neq += (uint32_t)__popc(em[i]);
    }
    if (lane == 0) {
      wcnt[warp * 2u] = ng;
      wcnt[warp * 2u + 1u] = neq;
    }
    __syncthreads();
    uint32_t gb = run_gt, eb = run_eq;
#pragma unroll
    for (uint32_t w = 0; w < kSelWarps; w++) {
      const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
      if (w < warp) gb += a, eb += b;
      run_gt += a;
      run_eq += b;
    }
    const uint32_t bit = 1u << lane, below = bit - 1u;
#pragma unroll
    for (uint32_t i = 0; i < kSelPfLines; i++) {
      const uint32_t at = s + i * 32u;
      if (gm[i] & bit) take[gb + (uint32_t)__popc(gm[i] & below)] = at;
      if (em[i] & bit) {
        const uint32_t j = eb + (uint32_t)__popc(em[i] & below);
        if (eq <= kSelPfCand) cand[j] = make_uint2(kv[i], at);
        else if (j >= eq - need) take[p.topk - need + (j - (eq - need))] = at;
      }
      gb += (uint32_t)__popc(gm[i]);
      eb += (uint32_t)__popc(em[i]);
    }
    __syncthreads();
  }
  const uint32_t ngt = p.topk - need;
  if (eq <= kSelPfCand) {
    uint32_t left = need, ceq = eq;
    uint32_t* const h = wcnt + 2u * kSelWarps + 4u;
    for (uint32_t top = shift; top > 0u;) {
      const uint32_t bits = top < 8u ? top : 8u, lo = top - bits;
      if (tid < 256u) h[tid] = 0u;
      __syncthreads();
      for (uint32_t i = tid; i < eq; i += T) {
        const uint32_t k = cand[i].x;
        if ((k >> top) == (prefix >> top)) atomicAdd(&h[(k >> lo) & ((1u << bits) - 1u)], 1u);
      }
      __syncthreads();
      sel_find(h, 256u, left, wcnt, pick);
      prefix |= pick[0] << lo;
      left = pick[1];
      ceq = pick[2];
      top = lo;
      __syncthreads();
    }
    const uint32_t skip = ceq - left;
    uint32_t base = ngt, ebase = 0u;
    for (uint32_t c0 = 0; c0 < eq; c0 += T) {
      const uint32_t i = c0 + tid;
      const uint2 c = i < eq ? cand[i] : make_uint2(0u, 0u);
      const uint32_t gm = __ballot_sync(0xFFFFFFFFu, i < eq && c.x > prefix), em = __ballot_sync(0xFFFFFFFFu, i < eq && c.x == prefix);
      if (lane == 0) {
        wcnt[warp * 2u] = (uint32_t)__popc(gm);
        wcnt[warp * 2u + 1u] = (uint32_t)__popc(em);
      }
      __syncthreads();
      uint32_t gb = base, eb = ebase;
#pragma unroll
      for (uint32_t w = 0; w < kSelWarps; w++) {
        const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
        if (w < warp) gb += a, eb += b;
        base += a;
        ebase += b;
      }
      const uint32_t bit = 1u << lane, below = bit - 1u;
      gb += (uint32_t)__popc(gm & below);
      eb += (uint32_t)__popc(em & below);
      if ((gm & bit) || ((em & bit) && eb >= skip)) take[gb + (eb > skip ? eb - skip : 0u)] = c.y;
      __syncthreads();
    }
  }
  for (uint32_t i = tid; i < p.topk; i += T) {
    const uint32_t x = take[i];
    const uint32_t at = i < ngt ? i + sel_below(take + ngt, need, x) : i - ngt + sel_below(take, ngt, x);
    sel[at] = (int32_t)x;
  }
}

/* ---- Certified Hybrid BF16 Tensor-Core K11 Prefill Scan & GVR-Fused Arena Selection ---------
 *
 * Every query element q_idx is BF16 (8-bit significand) and every finite E4M3 key converts
 * losslessly to BF16 (4-bit significand), so every product q_i * k_i is exact in FP32.
 * The tensor core's order and rounding of the sums are not specified, so the scores it gives are taken as estimates:
 *   |S_tc(r, s) - S_ref(r, s)| <= E_r = C_cert * Q_r * K_max + W_r * (sc_max + 1),
 * Q_r being the sum over the heads of |head weight| * ||q||, K_max the largest |scale| * ||key||, W_r a pad for products that
 * leave FP32's normal range. C_cert = 512 u (u = 2^-24) rests on what NVIDIA documents alone, accumulation "with at least
 * single precision" (PTX ISA 9.5, mma): 16 additions in each of 8 steps are 128 u to nearest or 256 u truncated, the
 * reference's own 127 u and the sum over the heads 10 u, 393 u in all.
 * "Handling of subnormal inputs" is not specified either, and the squares in ||q|| underflow below 2^-63. A row with a
 * query element that is not 0 and below 2^-60 therefore has no certificate: k_dsa_tc_repair scores it exactly.
 *
 * What the bound proves for a row:
 *   Let tau_tc be the topk-th largest S_tc(r, .). Then tau_tc - E_r <= tau_ref <= tau_tc + E_r.
 *   Any position with S_tc > tau_tc + 2*E_r is guaranteed in exact top-k; any with S_tc < tau_tc - 2*E_r
 *   is guaranteed out. Only positions in [bkt_lo - 2*E_r, bkt_hi + 2*E_r] (~15-50 of 32,768) are
 *   re-scored in exact sequential scalar FP32. Any special/NaN/overflow/uncertified row sets
 *   repair = 1 and is resolved bit-exactly by scratch-free k_dsa_tc_repair.
 *
 * Dispatch (group in [64, 256], topk == 2048, chunk_vis > 4,608, stride >= cert_off + 8):
 *   k_dsa_scan_tc (BF16 MMA scores + row/global certificates) ->
 *   k_dsa_select_tc (24-bit refined histogram + float4 compaction + exact scalar boundary re-score) ->
 *   k_dsa_tc_repair (launched alone without PDL; < 2 us early exit when any_repair == 0). */
constexpr uint32_t kTcSub = 128u;
constexpr uint32_t kTcBuckets = 4096u, kTcCand = 2048u;
constexpr uint32_t kTcMinVis = 4608u;
constexpr float kCertAlpha = 512.0f * 5.9604644775390625e-8f; /* 512 u = 2^-15 */
constexpr float kFtzPad = 1.2037062e-35f;                     /* > 4 * 2^-118 */
constexpr size_t kTcScanSmem = (size_t)kTcSub * 256u + (size_t)kTcSub * 4u;
constexpr size_t kTcSelSmem = ((size_t)kTcBuckets + 2048u + 2u * kSelWarps + 4u + 256u + 264u) * 4u;

struct alignas(16) DsaTcGlobal {
  float K_max;
  float sc_max;
  uint32_t any_repair;
  uint32_t pad;
};

struct alignas(16) DsaTcRow {
  float Qr;
  float Wr;
  uint32_t repair;
  uint32_t pad;
};
static_assert(sizeof(DsaTcGlobal) == 16u && sizeof(DsaTcRow) == 16u, "DsaTc cert struct sizes");

/* A query element or head weight the certificate does not cover: past 1e9, infinite or NaN. */
__device__ __forceinline__ bool dsa_tc_wide(float v) { return !(fabsf(v) <= 1e9f); }
/* And a query element so small that the tensor core may take it for 0 or that its square is not exact in ||q||. */
__device__ __forceinline__ bool dsa_tc_odd(float v) { return dsa_tc_wide(v) || (v != 0.0f && fabsf(v) < 0x1p-60f); }

__device__ __forceinline__ float okey_to_f32(uint32_t k) {
  if (k == 0u) return __uint_as_float(0x7FC00000u);
  const uint32_t b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  return __uint_as_float(b);
}

#ifdef __CUDA_ARCH__
__device__ __forceinline__ float dsa_fadd_ru(float a, float b) { return __fadd_ru(a, b); }
__device__ __forceinline__ float dsa_fsub_rd(float a, float b) { return __fsub_rd(a, b); }
__device__ __forceinline__ float dsa_fmul_ru(float a, float b) { return __fmul_ru(a, b); }
__device__ __forceinline__ void dsa_atomic_max_nonneg(float* addr, float val) { atomicMax((uint32_t*)addr, __float_as_uint(val)); }
__device__ __forceinline__ void dsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dsa_mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ float dsa_fadd_ru(float a, float b) { return a + b; }
__device__ __forceinline__ float dsa_fsub_rd(float a, float b) { return a - b; }
__device__ __forceinline__ float dsa_fmul_ru(float a, float b) { return a * b; }
__device__ __forceinline__ void dsa_atomic_max_nonneg(float*, float) {}
__device__ __forceinline__ void dsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void*) { r0 = r1 = r2 = r3 = 0u; }
__device__ __forceinline__ void dsa_mma_bf16(float[4], const uint32_t[4], uint32_t, uint32_t) {}
#endif

__device__ __forceinline__ DsaTcGlobal* dsa_tc_gcert(const DsaP& p) {
  return (DsaTcGlobal*)(p.scores + p.window + 4u);
}
__device__ __forceinline__ DsaTcRow* dsa_tc_rcert(const DsaP& p, uint32_t gr) {
  return (DsaTcRow*)(p.scores + (uint64_t)gr * p.stride + p.window);
}

/* Exact sequential scalar FP32 score in k_dsa_scan_rows / ReferenceBackend order (page-table safe). */
__device__ __forceinline__ float dsa_exact_scalar_score(const uint32_t* qsm, const float* hwsm, const SpkSlotView* sv, uint32_t kv_layer, uint32_t pos) {
  const uint64_t rec_at = spk_kv_row(sv, (uint64_t)pos);
  if (rec_at >> SPK_KV_PAGE_SHIFT == SPK_KV_PAGE_UNMAPPED) return -INFINITY;
  const uint32_t* kp = (const uint32_t*)((const uint8_t*)sv->index_keys[kv_layer] + rec_at * (uint64_t)(kTileDim + 4u));
  float acc[kTileHeads];
#pragma unroll
  for (uint32_t h = 0u; h < kTileHeads; h++) acc[h] = 0.0f;
  for (uint32_t d = 0u; d < 32u; d++) {
    const uint32_t kw = kp[d];
    const uint32_t kb0 = e4m3x2_as_bf16x2(kw & 0xFFFFu), kb1 = e4m3x2_as_bf16x2(kw >> 16);
    const float k0 = __uint_as_float(kb0 << 16), k1 = __uint_as_float(kb0 & 0xFFFF0000u);
    const float k2 = __uint_as_float(kb1 << 16), k3 = __uint_as_float(kb1 & 0xFFFF0000u);
#pragma unroll
    for (uint32_t h = 0u; h < kTileHeads; h++) {
      const uint32_t qw0 = qsm[h * 64u + 2u * d], qw1 = qsm[h * 64u + 2u * d + 1u];
      acc[h] = __fmaf_rn(__uint_as_float(qw0 << 16), k0, acc[h]);
      acc[h] = __fmaf_rn(__uint_as_float(qw0 & 0xFFFF0000u), k1, acc[h]);
      acc[h] = __fmaf_rn(__uint_as_float(qw1 << 16), k2, acc[h]);
      acc[h] = __fmaf_rn(__uint_as_float(qw1 & 0xFFFF0000u), k3, acc[h]);
    }
  }
  const float sc = __uint_as_float(kp[32]);
  float score = 0.0f;
#pragma unroll
  for (uint32_t h = 0u; h < kTileHeads; h++) score = __fadd_rn(score, __fmul_rn(hwsm[h], fmaxf(__fmul_rn(acc[h], sc), 0.0f)));
  return score;
}

/* Arch A Scan: BF16 TC scan writing scores[gr, pos] + computing K_max/sc_max & per-row Qr/Wr certs. */
__global__ void __launch_bounds__(256, 2) k_dsa_scan_tc(DsaP p) {
  spk_pdl_entry();
#ifdef __CUDA_ARCH__
  extern __shared__ uint32_t keysm[];
  uint4* keys_sm = (uint4*)keysm;
  float* sc_sm = (float*)(keysm + kTcSub * 64u);
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3u;
  const uint32_t nq = (p.group + kScanRows - 1u) / kScanRows;
  const uint64_t base = p.start_position + (uint64_t)p.first;
  const SpkSlotView* sv = p.slot;
  const uint64_t most = sv->capacity_tokens < p.stride ? sv->capacity_tokens : (uint64_t)p.stride;
  const uint64_t chunks = (base + p.group + kTcSub - 1u) / kTcSub;
  const bool by_keys = (gridDim.x % nq == 0u);
  const uint32_t norm_g = (most > base) ? min(nq - 1u, (uint32_t)((most - base - 1u) / kScanRows)) : 0u;
  const uint8_t* keys_base = (const uint8_t*)sv->index_keys[p.kv_layer];

  float blk_kmax = 0.0f, blk_scmax = 0.0f;
  uint32_t staged = 0xFFFFFFFFu;
  uint32_t qf[8][4];
  float hw0 = 0.0f, hw1 = 0.0f;
  uint64_t vis_lo = 0u, vis_hi = 0u;

  for (uint64_t item = blockIdx.x; item < (uint64_t)nq * chunks; item += gridDim.x) {
    const uint32_t g = by_keys ? (uint32_t)(item % nq) : (uint32_t)(item / chunks);
    const uint64_t ch = by_keys ? (item / nq) : (item % chunks);
    const uint32_t in = g * kScanRows;
    const uint64_t c0 = ch * kTcSub;
    const uint32_t rows = min(kScanRows, p.group - in);
    const uint64_t vis0 = base + (uint64_t)in + 1u;
    const uint64_t vlast = vis0 + rows - 1u, vmax = vlast < most ? vlast : most;
    if (vis0 > most || vmax <= p.topk || c0 >= vmax) continue;

    if (g != staged) {
      const uint32_t wr = in + warp * kTileRows;
      const uint32_t rlo = wr + (g8 >> 2), rhi = rlo + 2u;
      const bool ok0 = rlo < (in + rows), ok1 = rhi < (in + rows);
      const uint64_t ra_lo = (uint64_t)p.first + (uint64_t)wr;
      const uint16_t* p0 = p.q_idx + (ok0 ? (ra_lo * kTileHeads + g8) * kTileDim : 0u);
      const uint16_t* p1 = p.q_idx + (ok1 ? (ra_lo * kTileHeads + g8 + 8u) * kTileDim : 0u);
      float qn0 = 0.0f, qn1 = 0.0f;
      uint32_t sp0 = 0u, sp1 = 0u;
#pragma unroll
      for (uint32_t ks = 0u; ks < 8u; ks++) {
        qf[ks][0] = ok0 ? *(const uint32_t*)(p0 + ks * 16u + 2u * t4) : 0u;
        qf[ks][1] = ok1 ? *(const uint32_t*)(p1 + ks * 16u + 2u * t4) : 0u;
        qf[ks][2] = ok0 ? *(const uint32_t*)(p0 + ks * 16u + 8u + 2u * t4) : 0u;
        qf[ks][3] = ok1 ? *(const uint32_t*)(p1 + ks * 16u + 8u + 2u * t4) : 0u;
        const float a0 = __uint_as_float(qf[ks][0] << 16), a1 = __uint_as_float(qf[ks][0] & 0xFFFF0000u);
        const float a2 = __uint_as_float(qf[ks][2] << 16), a3 = __uint_as_float(qf[ks][2] & 0xFFFF0000u);
        qn0 = __fmaf_rn(a0, a0, __fmaf_rn(a1, a1, __fmaf_rn(a2, a2, __fmaf_rn(a3, a3, qn0))));
        if (dsa_tc_odd(a0) || dsa_tc_odd(a1) || dsa_tc_odd(a2) || dsa_tc_odd(a3)) sp0 = 1u;
        const float b0 = __uint_as_float(qf[ks][1] << 16), b1 = __uint_as_float(qf[ks][1] & 0xFFFF0000u);
        const float b2 = __uint_as_float(qf[ks][3] << 16), b3 = __uint_as_float(qf[ks][3] & 0xFFFF0000u);
        qn1 = __fmaf_rn(b0, b0, __fmaf_rn(b1, b1, __fmaf_rn(b2, b2, __fmaf_rn(b3, b3, qn1))));
        if (dsa_tc_odd(b0) || dsa_tc_odd(b1) || dsa_tc_odd(b2) || dsa_tc_odd(b3)) sp1 = 1u;
      }
      hw0 = ok0 ? p.head_w[ra_lo * kTileHeads + g8] : 0.0f;
      hw1 = ok1 ? p.head_w[ra_lo * kTileHeads + g8 + 8u] : 0.0f;
      if (dsa_tc_wide(hw0)) sp0 = 1u;
      if (dsa_tc_wide(hw1)) sp1 = 1u;
      vis_lo = ok0 ? (base + (uint64_t)rlo + 1u) : 0u;
      vis_hi = ok1 ? (base + (uint64_t)rhi + 1u) : 0u;
      if (ch == 0u || !by_keys) {
        qn0 = __fadd_rn(qn0, __shfl_xor_sync(0xFFFFFFFFu, qn0, 1));
        qn0 = __fadd_rn(qn0, __shfl_xor_sync(0xFFFFFFFFu, qn0, 2));
        qn1 = __fadd_rn(qn1, __shfl_xor_sync(0xFFFFFFFFu, qn1, 1));
        qn1 = __fadd_rn(qn1, __shfl_xor_sync(0xFFFFFFFFu, qn1, 2));
        sp0 |= __shfl_xor_sync(0xFFFFFFFFu, sp0, 1) | __shfl_xor_sync(0xFFFFFFFFu, sp0, 2);
        sp1 |= __shfl_xor_sync(0xFFFFFFFFu, sp1, 1) | __shfl_xor_sync(0xFFFFFFFFu, sp1, 2);
        const float qw0 = fabsf(hw0) * (1.0001f * sqrtf(qn0)), qw1 = fabsf(hw1) * (1.0001f * sqrtf(qn1));
        const float aw0 = fabsf(hw0), aw1 = fabsf(hw1);
        auto sum4f = [](float x) {
          return (x + __shfl_down_sync(0xFFFFFFFFu, x, 4)) + (__shfl_down_sync(0xFFFFFFFFu, x, 8) + __shfl_down_sync(0xFFFFFFFFu, x, 12));
        };
        auto or4 = [](uint32_t x) {
          return x | __shfl_down_sync(0xFFFFFFFFu, x, 4) | __shfl_down_sync(0xFFFFFFFFu, x, 8) | __shfl_down_sync(0xFFFFFFFFu, x, 12);
        };
        const float Q0 = sum4f(qw0), Q1 = sum4f(qw1), W0 = sum4f(aw0), W1 = sum4f(aw1);
        const uint32_t s0 = or4(sp0), s1 = or4(sp1);
        if ((g8 & 3u) == 0u && t4 == 0u) {
          if (ok0) {
            DsaTcRow* rc = dsa_tc_rcert(p, rlo);
            rc->Qr = s0 ? INFINITY : (1.0005f * kCertAlpha * Q0);
            rc->Wr = 1.0005f * kFtzPad * (W0 + 1.0f);
            rc->repair = 0u;
          }
          if (ok1) {
            DsaTcRow* rc = dsa_tc_rcert(p, rhi);
            rc->Qr = s1 ? INFINITY : (1.0005f * kCertAlpha * Q1);
            rc->Wr = 1.0005f * kFtzPad * (W1 + 1.0f);
            rc->repair = 0u;
          }
        }
      }
      staged = g;
    }

    const uint64_t k0 = spk_kv_row(sv, c0);
    const bool mapped = k0 >> SPK_KV_PAGE_SHIFT != SPK_KV_PAGE_UNMAPPED;
    const uint32_t n = vmax - c0 < kTcSub ? (uint32_t)(vmax - c0) : kTcSub;
    const uint32_t wr = in + warp * kTileRows;
    const uint32_t row_lo = wr + (g8 >> 2), row_hi = row_lo + 2u;

    if (!mapped) {
      if ((g8 & 3u) == 0u) {
        for (uint32_t j = t4; j < n; j += 4u) {
          if (vis_lo > p.topk && vis_lo <= most && c0 + j < vis_lo) p.scores[(uint64_t)row_lo * p.stride + c0 + j] = -INFINITY;
          if (vis_hi > p.topk && vis_hi <= most && c0 + j < vis_hi) p.scores[(uint64_t)row_hi * p.stride + c0 + j] = -INFINITY;
        }
      }
      continue;
    }

    const uint32_t k = tid >> 1, half = tid & 1u;
    const bool need_norm = (g == norm_g) || !by_keys;
    float sq = 0.0f;
    uint32_t nanm = 0u;
    if (k < n) {
      const uint32_t* kp = (const uint32_t*)(keys_base + (k0 + (uint64_t)k) * (uint64_t)(kTileDim + 4u)) + half * 16u;
#pragma unroll
      for (uint32_t j = 0u; j < 8u; j++) {
        const uint32_t w0 = kp[2u * j], w1 = kp[2u * j + 1u];
        if (need_norm) {
          nanm |= (((w0 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u);
          nanm |= (((w1 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u);
        }
        const uint32_t b0 = e4m3x2_as_bf16x2(w0 & 0xFFFFu), b1 = e4m3x2_as_bf16x2(w0 >> 16);
        const uint32_t b2 = e4m3x2_as_bf16x2(w1 & 0xFFFFu), b3 = e4m3x2_as_bf16x2(w1 >> 16);
        const uint32_t col = (half * 8u + j) ^ (k & 7u);
        keys_sm[k * 16u + col] = make_uint4(b0, b1, b2, b3);
        if (need_norm) {
          const float f0 = __uint_as_float(b0 << 16), f1 = __uint_as_float(b0 & 0xFFFF0000u);
          const float f2 = __uint_as_float(b1 << 16), f3 = __uint_as_float(b1 & 0xFFFF0000u);
          const float f4 = __uint_as_float(b2 << 16), f5 = __uint_as_float(b2 & 0xFFFF0000u);
          const float f6 = __uint_as_float(b3 << 16), f7 = __uint_as_float(b3 & 0xFFFF0000u);
          sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, __fmaf_rn(f2, f2, __fmaf_rn(f3, f3, sq))));
          sq = __fmaf_rn(f4, f4, __fmaf_rn(f5, f5, __fmaf_rn(f6, f6, __fmaf_rn(f7, f7, sq))));
        }
      }
      if (half == 0u) sc_sm[k] = *(const float*)(keys_base + (k0 + (uint64_t)k) * (uint64_t)(kTileDim + 4u) + kTileDim);
    }
    if (need_norm) {
      sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 1));
      nanm |= __shfl_xor_sync(0xFFFFFFFFu, nanm, 1);
      if (k < n && half == 0u) {
        const float sc = sc_sm[k], asc = fabsf(sc);
        const bool spec = (nanm != 0u) || !isfinite(sc) || asc > 1e9f;
        blk_kmax = fmaxf(blk_kmax, spec ? INFINITY : (1.0001f * asc * sqrtf(sq)));
        blk_scmax = fmaxf(blk_scmax, spec ? INFINITY : asc);
      }
    }
    __syncthreads();

    const uint32_t r_off = (lane & 7u) + ((lane >> 4) * 8u);
    for (uint32_t n0 = 0u; n0 < n; n0 += 32u) {
      float acc[4][4];
#pragma unroll
      for (uint32_t t = 0u; t < 4u; t++)
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) acc[t][i] = 0.0f;
#pragma unroll
      for (uint32_t ks = 0u; ks < 8u; ks++) {
        const uint32_t c_idx = ks * 2u + ((lane >> 3) & 1u);
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        const uint32_t rk0 = (n0 + r_off < n) ? (n0 + r_off) : 0u;
        dsa_ldmatrix_x4(b0, b1, b2, b3, &keys_sm[rk0 * 16u + (c_idx ^ (rk0 & 7u))]);
        const uint32_t rk1 = (n0 + 16u + r_off < n) ? (n0 + 16u + r_off) : 0u;
        dsa_ldmatrix_x4(b4, b5, b6, b7, &keys_sm[rk1 * 16u + (c_idx ^ (rk1 & 7u))]);
        dsa_mma_bf16(acc[0], qf[ks], b0, b1);
        dsa_mma_bf16(acc[1], qf[ks], b2, b3);
        dsa_mma_bf16(acc[2], qf[ks], b4, b5);
        dsa_mma_bf16(acc[3], qf[ks], b6, b7);
      }
      auto sum4 = [](float x) {
        const float t1 = __shfl_down_sync(0xFFFFFFFFu, x, 4);
        const float t2 = __shfl_down_sync(0xFFFFFFFFu, x, 8);
        const float t3 = __shfl_down_sync(0xFFFFFFFFu, x, 12);
        return __fadd_rn(__fadd_rn(__fadd_rn(x, t1), t2), t3);
      };
#pragma unroll
      for (uint32_t t = 0u; t < 4u; t++) {
        const uint32_t kcol0 = n0 + t * 8u + 2u * t4, kcol1 = kcol0 + 1u;
        const float sc0 = (kcol0 < n) ? sc_sm[kcol0] : 0.0f;
        const float sc1 = (kcol1 < n) ? sc_sm[kcol1] : 0.0f;
        const float s0 = sum4(__fmul_rn(hw0, fmaxf(__fmul_rn(acc[t][0], sc0), 0.0f)));
        const float s1 = sum4(__fmul_rn(hw0, fmaxf(__fmul_rn(acc[t][1], sc1), 0.0f)));
        const float s2 = sum4(__fmul_rn(hw1, fmaxf(__fmul_rn(acc[t][2], sc0), 0.0f)));
        const float s3 = sum4(__fmul_rn(hw1, fmaxf(__fmul_rn(acc[t][3], sc1), 0.0f)));
        if ((g8 & 3u) == 0u) {
          if (vis_lo > p.topk && vis_lo <= most) {
            if (c0 + kcol1 < vis_lo) *(float2*)(p.scores + (uint64_t)row_lo * p.stride + c0 + kcol0) = make_float2(s0, s1);
            else if (c0 + kcol0 < vis_lo) p.scores[(uint64_t)row_lo * p.stride + c0 + kcol0] = s0;
          }
          if (vis_hi > p.topk && vis_hi <= most) {
            if (c0 + kcol1 < vis_hi) *(float2*)(p.scores + (uint64_t)row_hi * p.stride + c0 + kcol0) = make_float2(s2, s3);
            else if (c0 + kcol0 < vis_hi) p.scores[(uint64_t)row_hi * p.stride + c0 + kcol0] = s2;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    blk_kmax = fmaxf(blk_kmax, __shfl_xor_sync(0xFFFFFFFFu, blk_kmax, o));
    blk_scmax = fmaxf(blk_scmax, __shfl_xor_sync(0xFFFFFFFFu, blk_scmax, o));
  }
  if (lane == 0u && (blk_kmax > 0.0f || blk_scmax > 0.0f)) {
    DsaTcGlobal* gc = dsa_tc_gcert(p);
    dsa_atomic_max_nonneg(&gc->K_max, blk_kmax);
    dsa_atomic_max_nonneg(&gc->sc_max, blk_scmax);
  }
#else
  (void)p;
#endif
}

/* Arch A Select: 2-read certified select over scores[gr, 0..len) with exact scalar FP32 re-score of cand[]. */
__global__ void __launch_bounds__(kSelWarps * 32, 2) k_dsa_select_tc(DsaP p) {
  spk_pdl_entry();
#ifdef __CUDA_ARCH__
  extern __shared__ __align__(8) uint32_t selsm[];
  constexpr uint32_t T = kSelWarps * 32u;
  uint32_t* const hist = selsm;
  uint2* const cand = (uint2*)selsm;
  uint32_t* const take = selsm + kTcBuckets;
  uint32_t* const wcnt = take + p.topk;
  uint32_t* const pick = wcnt + 2u * kSelWarps;
  uint32_t* const h256 = pick + 4u;
  uint32_t* const qsm = h256 + 256u;
  float* const hwsm = (float*)(qsm + 256u);

  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t gr = blockIdx.x, r = p.first + gr;
  if (r >= p.rows) return;
  const SpkSlotView* sv = p.slot;
  const uint64_t visible = p.start_position + (uint64_t)r + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > sv->capacity_tokens) {
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += T) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }

  DsaTcGlobal* const gc = dsa_tc_gcert(p);
  DsaTcRow* const rcp = dsa_tc_rcert(p, gr);
  const float K_max = gc->K_max, sc_max = gc->sc_max;
  const float Qr = rcp->Qr, Wr = rcp->Wr;
  if (!isfinite(K_max) || !isfinite(sc_max) || !isfinite(Qr)) {
    if (tid == 0u) { rcp->repair = 1u; atomicAdd(&gc->any_repair, 1u); }
    return;
  }
  const float E_row = dsa_fadd_ru(dsa_fmul_ru(Qr, K_max), dsa_fmul_ru(Wr, dsa_fadd_ru(sc_max, 1.0f)));
  const float two_E = dsa_fmul_ru(2.0f, E_row);
  if (!isfinite(two_E)) {
    if (tid == 0u) { rcp->repair = 1u; atomicAdd(&gc->any_repair, 1u); }
    return;
  }

  const float* sc = p.scores + (uint64_t)gr * p.stride;
  const uint32_t len = (uint32_t)visible;
  const uint32_t len4 = len >> 2;
  const float4* sc4 = (const float4*)sc;
  for (uint32_t i = tid; i < kTcBuckets; i += T) hist[i] = 0u;
  __syncthreads();
  for (uint32_t i4 = tid; i4 < len4; i4 += T) {
    const float4 fv = sc4[i4];
    const float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
      const uint32_t bin = okey(arr[j]) >> 20;
      const uint32_t peers = __match_any_sync(__activemask(), bin);
      if (lane == (uint32_t)__ffs(peers) - 1u) atomicAdd(&hist[bin], (uint32_t)__popc(peers));
    }
  }
  for (uint32_t s = (len4 << 2) + tid; s < len; s += T) atomicAdd(&hist[okey(sc[s]) >> 20], 1u);
  __syncthreads();
  sel_find(hist, kTcBuckets, p.topk, wcnt, pick);
  const uint32_t bkt = pick[0];
  const uint32_t left1 = pick[1];
  __syncthreads();

  /* Pass 1b: Refine top-12 bucket to 24-bit precision (bits 19..8 -> 2^-15 width, 4096x narrower!). */
  for (uint32_t i = tid; i < kTcBuckets; i += T) hist[i] = 0u;
  __syncthreads();
  for (uint32_t i4 = tid; i4 < len4; i4 += T) {
    const float4 fv = sc4[i4];
    const uint32_t k0 = okey(fv.x), k1 = okey(fv.y), k2 = okey(fv.z), k3 = okey(fv.w);
    if ((k0 >> 20) == bkt) atomicAdd(&hist[(k0 >> 8) & 0xFFFu], 1u);
    if ((k1 >> 20) == bkt) atomicAdd(&hist[(k1 >> 8) & 0xFFFu], 1u);
    if ((k2 >> 20) == bkt) atomicAdd(&hist[(k2 >> 8) & 0xFFFu], 1u);
    if ((k3 >> 20) == bkt) atomicAdd(&hist[(k3 >> 8) & 0xFFFu], 1u);
  }
  for (uint32_t s = (len4 << 2) + tid; s < len; s += T) {
    const uint32_t k = okey(sc[s]);
    if ((k >> 20) == bkt) atomicAdd(&hist[(k >> 8) & 0xFFFu], 1u);
  }
  __syncthreads();
  sel_find(hist, kTcBuckets, left1, wcnt, pick);
  const uint32_t top24 = (bkt << 12) | pick[0];
  __syncthreads();

  const float bkt_lo_f = okey_to_f32(top24 << 8);
  const float bkt_hi_f = okey_to_f32((top24 << 8) | 0xFFu);
  const float lo_f = dsa_fsub_rd(bkt_lo_f, two_E);
  const float hi_f = dsa_fadd_ru(bkt_hi_f, two_E);
  if (!isfinite(bkt_lo_f) || !isfinite(bkt_hi_f) || !isfinite(lo_f) || !isfinite(hi_f)) {
    if (tid == 0u) { rcp->repair = 1u; atomicAdd(&gc->any_repair, 1u); }
    return;
  }
  const uint32_t lo_key = okey(lo_f);
  const uint32_t hi_key = okey(hi_f);

  uint32_t run_gt = 0u, run_amb = 0u;
  for (uint32_t c0 = 0u; c0 < len; c0 += T * 4u) {
    const uint32_t p0 = c0 + warp * 128u + lane * 4u;
    float arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 + 4u <= len) {
      const float4 fv = sc4[p0 >> 2];
      arr[0] = fv.x; arr[1] = fv.y; arr[2] = fv.z; arr[3] = fv.w;
    } else {
#pragma unroll
      for (uint32_t j = 0u; j < 4u; j++) if (p0 + j < len) arr[j] = sc[p0 + j];
    }
    uint32_t gmask = 0u, amask = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
      if (p0 + j < len) {
        const uint32_t k = okey(arr[j]);
        if (k > hi_key) gmask |= (1u << j);
        else if (k >= lo_key) amask |= (1u << j);
      }
    }
    const uint32_t ng = (uint32_t)__popc(gmask), na = (uint32_t)__popc(amask);
    uint32_t gpre = ng, apre = na;
#pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1) {
      const uint32_t xg = __shfl_up_sync(0xFFFFFFFFu, gpre, o);
      const uint32_t xa = __shfl_up_sync(0xFFFFFFFFu, apre, o);
      if (lane >= o) { gpre += xg; apre += xa; }
    }
    if (lane == 31u) { wcnt[warp * 2u] = gpre; wcnt[warp * 2u + 1u] = apre; }
    __syncthreads();
    uint32_t gb = run_gt + (gpre - ng), ab = run_amb + (apre - na);
#pragma unroll
    for (uint32_t w = 0u; w < kSelWarps; w++) {
      const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
      if (w < warp) gb += a, ab += b;
      run_gt += a;
      run_amb += b;
    }
#pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
      if (gmask & (1u << j)) { if (gb < p.topk) take[gb] = p0 + j; gb++; }
      if (amask & (1u << j)) { if (ab < kTcCand) cand[ab] = make_uint2(0u, p0 + j); ab++; }
    }
    __syncthreads();
  }

  if (run_gt > p.topk || run_amb > kTcCand || run_gt + run_amb < p.topk) {
    if (tid == 0u) { rcp->repair = 1u; atomicAdd(&gc->any_repair, 1u); }
    return;
  }

  if (tid < 256u) qsm[tid] = ((const uint32_t*)(p.q_idx + (uint64_t)r * (kTileHeads * kTileDim)))[tid];
  if (tid < kTileHeads) hwsm[tid] = p.head_w[(uint64_t)r * kTileHeads + tid];
  __syncthreads();
  for (uint32_t i = tid; i < run_amb; i += T) cand[i].x = okey(dsa_exact_scalar_score(qsm, hwsm, sv, p.kv_layer, cand[i].y));
  __syncthreads();

  const uint32_t ngt = run_gt, need = p.topk - ngt;
  if (need > 0u) {
    uint32_t prefix = 0u, left = need, ceq = run_amb;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256u) h256[tid] = 0u;
      __syncthreads();
      for (uint32_t i = tid; i < run_amb; i += T) {
        const uint32_t k = cand[i].x;
        if (shift == 24 || (k >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&h256[(k >> shift) & 255u], 1u);
      }
      __syncthreads();
      sel_find(h256, 256u, left, wcnt, pick);
      prefix |= pick[0] << shift;
      left = pick[1];
      ceq = pick[2];
      __syncthreads();
    }
    const uint32_t skip = ceq - left;
    uint32_t base_i = ngt, ebase = 0u;
    for (uint32_t c0 = 0u; c0 < run_amb; c0 += T) {
      const uint32_t i = c0 + tid;
      const uint2 c = i < run_amb ? cand[i] : make_uint2(0u, 0u);
      const uint32_t gm = __ballot_sync(0xFFFFFFFFu, i < run_amb && c.x > prefix);
      const uint32_t em = __ballot_sync(0xFFFFFFFFu, i < run_amb && c.x == prefix);
      if (lane == 0u) { wcnt[warp * 2u] = (uint32_t)__popc(gm); wcnt[warp * 2u + 1u] = (uint32_t)__popc(em); }
      __syncthreads();
      uint32_t gb = base_i, eb = ebase;
#pragma unroll
      for (uint32_t w = 0u; w < kSelWarps; w++) {
        const uint32_t a = wcnt[w * 2u], b = wcnt[w * 2u + 1u];
        if (w < warp) gb += a, eb += b;
        base_i += a;
        ebase += b;
      }
      const uint32_t bit = 1u << lane, below = bit - 1u;
      gb += (uint32_t)__popc(gm & below);
      eb += (uint32_t)__popc(em & below);
      if ((gm & bit) || ((em & bit) && eb >= skip)) take[gb + (eb > skip ? eb - skip : 0u)] = c.y;
      __syncthreads();
    }
  }
  for (uint32_t i = tid; i < p.topk; i += T) {
    const uint32_t x = take[i];
    const uint32_t at = i < ngt ? i + sel_below(take + ngt, need, x) : i - ngt + sel_below(take, ngt, x);
    sel[at] = (int32_t)x;
  }
#else
  (void)p;
#endif
}

/* Exact Repair Kernel: launched alone (no PDL SM contention). Early-exits in < 2 us when
 * gcert->any_repair == 0. On any uncertified row, recomputes exact sequential scalar FP32 scores
 * once into p.scores and runs exact 4-pass radix select. */
__global__ void __launch_bounds__(256, 2) k_dsa_tc_repair(DsaP p) {
#ifdef __CUDA_ARCH__
  const DsaTcGlobal* const gc = dsa_tc_gcert(p);
  if (gc->any_repair == 0u) return;
  const uint32_t gr = blockIdx.x, r = p.first + gr;
  if (r >= p.rows) return;
  if (dsa_tc_rcert(p, gr)->repair == 0u) return;

  __shared__ uint32_t hist[256];
  __shared__ uint32_t wcnt[8][2];
  __shared__ uint32_t pick[3];
  __shared__ uint32_t qsm[256];
  __shared__ float hwsm[4];
  constexpr uint32_t T = 256u;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const SpkSlotView* sv = p.slot;
  const uint64_t visible = p.start_position + (uint64_t)r + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > sv->capacity_tokens) {
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += T) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }
  qsm[tid] = ((const uint32_t*)(p.q_idx + (uint64_t)r * (kTileHeads * kTileDim)))[tid];
  if (tid < kTileHeads) hwsm[tid] = p.head_w[(uint64_t)r * kTileHeads + tid];
  __syncthreads();

  const uint32_t len = (uint32_t)visible;
  float* const rsc = p.window ? (p.scores + (uint64_t)gr * p.stride) : nullptr;
  if (rsc) {
    for (uint32_t s = tid; s < len; s += T) rsc[s] = dsa_exact_scalar_score(qsm, hwsm, sv, p.kv_layer, s);
    __syncthreads();
  }
  uint32_t prefix = 0u, need = p.topk, eq = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t s = tid; s < len; s += T) {
      const uint32_t k = okey(rsc ? rsc[s] : dsa_exact_scalar_score(qsm, hwsm, sv, p.kv_layer, s));
      if (shift == 24 || (k >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (warp == 0u) {
      uint32_t c[8], own = 0u;
#pragma unroll
      for (uint32_t i = 0u; i < 8u; i++) c[i] = hist[255u - (lane * 8u + i)];
#pragma unroll
      for (uint32_t i = 0u; i < 8u; i++) own += c[i];
      uint32_t upto = own;
#pragma unroll
      for (uint32_t o = 1u; o < 32u; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, upto, o);
        if (lane >= o) upto += x;
      }
      uint32_t cum = upto - own;
      if (cum < need && upto >= need) {
        uint32_t i = 0u;
        for (; i < 7u; i++) {
          if (cum + c[i] >= need) break;
          cum += c[i];
        }
        pick[0] = 255u - (lane * 8u + i);
        pick[1] = need - cum;
        pick[2] = c[i];
      }
    }
    __syncthreads();
    prefix |= pick[0] << shift;
    need = pick[1];
    eq = pick[2];
  }
  const uint32_t skip = eq - need;
  uint32_t run_gt = 0u, run_eq = 0u;
  for (uint32_t c0 = 0u; c0 < len; c0 += T) {
    const uint32_t s = c0 + tid;
    const uint32_t k = s < len ? okey(rsc ? rsc[s] : dsa_exact_scalar_score(qsm, hwsm, sv, p.kv_layer, s)) : 0u;
    const bool gt = s < len && k > prefix, e = s < len && k == prefix;
    const uint32_t gm = __ballot_sync(0xFFFFFFFFu, gt), em = __ballot_sync(0xFFFFFFFFu, e);
    if (lane == 0u) { wcnt[warp][0] = (uint32_t)__popc(gm); wcnt[warp][1] = (uint32_t)__popc(em); }
    __syncthreads();
    uint32_t gb = run_gt, eb = run_eq, gall = 0u, eall = 0u;
    for (uint32_t w = 0u; w < 8u; w++) {
      const uint32_t a = wcnt[w][0], b = wcnt[w][1];
      if (w < warp) { gb += a; eb += b; }
      gall += a; eall += b;
    }
    const uint32_t below = (1u << lane) - 1u;
    gb += (uint32_t)__popc(gm & below);
    eb += (uint32_t)__popc(em & below);
    if (gt || (e && eb >= skip)) sel[gb + (eb > skip ? eb - skip : 0u)] = (int32_t)s;
    run_gt += gall;
    run_eq += eall;
    __syncthreads();
  }
#else
  (void)p;
#endif
}

/* ---- K12 ------------------------------------------------------------------------------------ */

const uint32_t kChunk = 32;     /* selected positions per chunk: one line of `sel` */
const uint32_t kSmqaDecodeRows = 8; /* rows of a window (SpkStepCtl::window_ids) that are split over blocks like a single row */
const uint32_t kSmqaHeads = 16; /* heads the register and shared-memory layouts of K12 hold */

struct SmqaP {
  const uint16_t* qkv;
  const int32_t* sel;
  uint16_t* out;
  float* parts;
  const SpkStepCtl* ctl;
  const SpkSlotView* slot; /* entry e's at e · slot_stride */
  uint64_t slot_stride;
  float scale;
  uint32_t per; /* rows of an entry, as in DsaP */
  uint32_t rows, kv_layer, heads, hd, topk, commit;
  uint32_t nblk, cpb; /* blocks a row is split over; chunks each of them walks */
};

/* The KV record of selected position `s`, which is `s` in a slot without a page table; −1 for none
 * (`s` < 0), and for one in a page that is not mapped. From here on K12 has records where it had
 * positions: every reader of `spos` wants an address, or to know whether there is one. A record is below
 * 2^31 (ADR-017 §4). */
__device__ __forceinline__ int32_t smqa_row(const SpkSlotView* sv, int32_t s) {
  if (s < 0) return -1;
  const uint64_t at = spk_kv_row(sv, (uint64_t)s);
  return at >> 31 ? -1 : (int32_t)at;
}

/* One row's record in `parts` when a row is split over `nblk` blocks: (maximum, sum) per head and
 * block, `[heads][nblk][2]` padded to a line, then the partial sums `[nblk][heads][hd → 32]`. */
__host__ __device__ __forceinline__ uint32_t smqa_hdr_floats(uint32_t heads, uint32_t nblk) { return (2u * heads * nblk + 31u) & ~31u; }
__host__ __device__ __forceinline__ uint32_t smqa_row_floats(uint32_t heads, uint32_t hd, uint32_t nblk) {
  return smqa_hdr_floats(heads, nblk) + nblk * heads * ((hd + 31u) & ~31u);
}

/* K12, position-major: a KV row is read once, for all heads, and only as whole lines.
 *
 * A block takes `cpb` chunks of 32 selected positions of one row. Per chunk it copies the 32 KV
 * rows into shared memory (a warp loads a line per instruction; the copy starts each row at
 * offset 0), computes the heads × 32 scores from there, and adds the chunk to a running softmax:
 * the maximum so far, the sum of exp(score − maximum), and per channel Σ exp(score − maximum) · V,
 * all rescaled when the maximum moves. With one block per row the block divides and stores the
 * output; with several, each stores its (maximum, sum, partial sums) and `k_smqa_merge` combines
 * them in block order. Nothing here depends on timing: the result is a function of the inputs
 * and of (nblk, cpb).
 *
 * Threads. Scores: warp w owns positions 4w … 4w+3 of the chunk; a lane owns one of them and one
 * of eight 32-channel slices (four per scale group), keeps its 32 key values in registers for all
 * heads, and the slices of a position meet by shuffles. Values: thread c owns channel c of every
 * head. Shared: rows[32][kvb] | q[16][32][8] | sc[16][32] | wv[groups][32][16] | pos[32] |
 * run[3][16] | flag. `q` is laid out so that the eight slices of a warp read eight banks.
 *
 * KV row arrays are 4-byte aligned (they are allocations); a line that holds a row's first or
 * last bytes lies in the same page as those bytes, so whole-line loads stay inside the mapping. */
__global__ void __launch_bounds__(256, 2) k_smqa(SmqaP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t smw[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : blockIdx.x, blk = blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t hd = p.hd, H = p.heads, ng = (hd + 127u) / 128u, kvb = 2u * hd + 8u * ng, wpr = kvb / 4u;
  uint32_t* rowsm = smw;
  float* qs = (float*)(rowsm + kChunk * wpr);
  float* sc = qs + kSmqaHeads * 256u;
  float* wv = sc + kSmqaHeads * kChunk;
  int32_t* spos = (int32_t*)(wv + ng * kChunk * kSmqaHeads);
  float* run = (float*)(spos + kChunk);
  uint32_t* flag = (uint32_t*)(run + 3u * kSmqaHeads);
  const SpkSlotView* sv = row_at(p.slot, p.slot_stride, r / p.per);
  const uint64_t cap = sv->capacity_tokens;
  const uint8_t* kv = (const uint8_t*)sv->kv_rows[p.kv_layer];
  const uint16_t* qr = p.qkv + (uint64_t)r * (H + 2u) * hd;
  const int32_t* sel = p.sel + (uint64_t)r * p.topk;
  const uint32_t nchunks = (p.topk + kChunk - 1u) / kChunk;
  const uint32_t c0 = blk * p.cpb, c1 = c0 + p.cpb < nchunks ? c0 + p.cpb : nchunks;

  if (tid < kSmqaHeads) {
    run[tid] = -INFINITY;                 /* the maximum so far */
    run[kSmqaHeads + tid] = 0.0f;         /* Σ exp(score − maximum) */
    run[2u * kSmqaHeads + tid] = 0.0f;    /* the factor the last chunk rescaled by */
  }
  float acc[kSmqaHeads];
#pragma unroll
  for (uint32_t h = 0; h < kSmqaHeads; h++) acc[h] = 0.0f;
  bool staged = false;
  for (uint32_t ci = c0; ci < c1; ci++) {
    /* The chunk's positions. One that is not selected, or lies past the capacity (the reference
     * rejects that), counts for nothing. */
    if (warp == 0) {
      const uint32_t i = ci * kChunk + lane;
      const int32_t s = i < p.topk ? sel[i] : -1;
      const int32_t ok = smqa_row(sv, (s >= 0 && (uint64_t)s < cap) ? s : -1);
      spos[lane] = ok;
      const uint32_t any = __ballot_sync(0xFFFFFFFFu, ok >= 0);
      if (lane == 0) *flag = any;
    }
    __syncthreads();
    const bool work = *flag != 0u;
    if (!work) {
      __syncthreads(); /* every thread has read the flag before warp 0 writes the next one */
      continue;
    }
    if (!staged) {
      /* q[h][c][j] = q_h[32j + c], zero past the head dimension and past the heads. */
      for (uint32_t i = tid; i < kSmqaHeads * 256u; i += 256u) {
        const uint32_t h = i >> 8, ch = i & 255u;
        qs[((h << 5) + (ch & 31u)) * 8u + (ch >> 5)] = (h < H && ch < hd) ? bf16_to_f32(qr[h * hd + ch]) : 0.0f;
      }
      staged = true;
    }
    /* The chunk's KV rows, line by line: warp w takes positions w, w + 8, … */
    for (uint32_t pp = warp; pp < kChunk; pp += 8u) {
      const int32_t s = spos[pp];
      if (s < 0) continue;
      const uintptr_t a = (uintptr_t)(kv + (uint64_t)s * kvb), a0 = a & ~(uintptr_t)127u;
      const uint32_t o = (uint32_t)(a - a0), nl = (o + kvb + 127u) >> 7;
      uint32_t* dst = rowsm + pp * wpr;
      for (uint32_t l = 0; l < nl; l++) {
        const uint32_t w = ((const uint32_t*)a0)[l * 32u + lane];
        const int32_t at = (int32_t)(l * 128u + lane * 4u) - (int32_t)o;
        if (at >= 0 && (uint32_t)at < kvb) dst[at >> 2] = w;
      }
    }
    __syncthreads();

    /* Scores: (q_h · K_s) · hd^(−1/2), the key's group scale applied to each group's sum. */
    {
      const uint32_t j = lane & 7u, pp = warp * 4u + (lane >> 3), g = j >> 2;
      const uint32_t* kw = rowsm + pp * wpr + j * 8u;
      float kreg[32];
#pragma unroll
      for (uint32_t k = 0; k < 8u; k++) {
        const uint32_t w = (j * 32u + k * 4u < hd) ? kw[k] : 0u;
#pragma unroll
        for (uint32_t b = 0; b < 4u; b++) kreg[k * 4u + b] = e4m3_to_f32((w >> (8u * b)) & 255u);
      }
      float a[kSmqaHeads];
#pragma unroll
      for (uint32_t h = 0; h < kSmqaHeads; h++) a[h] = 0.0f;
      const float* qj = qs + j;
#pragma unroll
      for (uint32_t c = 0; c < 32u; c++) {
#pragma unroll
        for (uint32_t h = 0; h < kSmqaHeads; h++) a[h] = __fmaf_rn(kreg[c], qj[((h << 5) + c) * 8u], a[h]);
      }
      const float ksc = g < ng ? __uint_as_float(rowsm[pp * wpr + hd / 2u + g]) : 0.0f;
      const bool ok = spos[pp] >= 0;
#pragma unroll
      for (uint32_t h = 0; h < kSmqaHeads; h++) {
        float v = a[h];
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
        v = __fmul_rn(v, ksc);
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
        if (j == 0u) sc[h * kChunk + pp] = ok ? __fmul_rn(v, p.scale) : -INFINITY;
      }
    }
    __syncthreads();

    /* The chunk joins the running softmax: warp w takes heads w and w + 8, a lane one position. */
    for (uint32_t hh = warp; hh < kSmqaHeads; hh += 8u) {
      const float s = sc[hh * kChunk + lane];
      const float m0 = run[hh], z0 = run[kSmqaHeads + hh];
      const float m1 = fmaxf(m0, warp_max(s));
      const float e = s == -INFINITY ? 0.0f : expf(__fsub_rn(s, m1));
      const float z = warp_add(e);
      const float f = m0 == -INFINITY ? 0.0f : expf(__fsub_rn(m0, m1));
      for (uint32_t g = 0; g < ng; g++)
        wv[(g * kChunk + lane) * kSmqaHeads + hh] = e > 0.0f ? __fmul_rn(e, __uint_as_float(rowsm[lane * wpr + hd / 2u + ng + g])) : 0.0f;
      if (lane == 0) {
        run[hh] = m1;
        run[kSmqaHeads + hh] = __fmaf_rn(z0, f, z);
        run[2u * kSmqaHeads + hh] = f;
      }
    }
    __syncthreads();

    /* Σ exp(score − maximum) · V_s: thread c adds the chunk's 32 positions for every head. */
    if (tid < hd) {
#pragma unroll
      for (uint32_t h = 0; h < kSmqaHeads; h++) acc[h] = __fmul_rn(acc[h], run[2u * kSmqaHeads + h]);
      const uint8_t* vb = (const uint8_t*)rowsm + hd + tid;
      const float* wg = wv + (tid >> 7) * kChunk * kSmqaHeads;
      for (uint32_t pp = 0; pp < kChunk; pp++) {
        if (spos[pp] < 0) continue;
        const float v = e4m3_to_f32(vb[pp * kvb]);
#pragma unroll
        for (uint32_t h = 0; h < kSmqaHeads; h++) acc[h] = __fmaf_rn(wg[pp * kSmqaHeads + h], v, acc[h]);
      }
    }
    __syncthreads();
  }

  if (p.nblk == 1u) {
    /* out_h = Σ_s p[s] · V_s. Nothing selected (the reference rejects it): zeros. */
    if (tid < hd) {
      uint16_t* o = p.out + (uint64_t)r * H * hd + tid;
      for (uint32_t h = 0; h < H; h++) {
        const float z = run[kSmqaHeads + h];
        o[h * hd] = f32_to_bf16(z > 0.0f ? acc[h] / z : 0.0f);
      }
    }
    return;
  }
  float* rec = p.parts + (uint64_t)blockIdx.x * smqa_row_floats(H, hd, p.nblk);
  if (tid < H) {
    float* hdr = rec + ((uint64_t)tid * p.nblk + blk) * 2u;
    hdr[0] = run[tid];
    hdr[1] = run[kSmqaHeads + tid];
  }
  if (tid < hd) {
    float* part = rec + smqa_hdr_floats(H, p.nblk) + (uint64_t)blk * H * ((hd + 31u) & ~31u) + tid;
    for (uint32_t h = 0; h < H; h++) part[h * ((hd + 31u) & ~31u)] = acc[h];
  }
}

/* ---- K12 on the tensor core ------------------------------------------------------------------ */

/* D(16×8, f32) += A(16×16, bf16) · B(16×8, bf16); the fragment maps of `mma_m16n8k16`. */
__device__ __forceinline__ void mma_bf16_acc(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/* Two E4M3 codes (low byte first) → the same two values as a BF16 pair, exactly: E4M3 → FP16 is
 * exact in hardware, and every E4M3 value has ≤ 3 mantissa bits so its FP32 low 16 bits are zero. */
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t codes) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)codes));
  const float lo = __half2float(__ushort_as_half((uint16_t)(h & 0xFFFFu)));
  const float hi = __half2float(__ushort_as_half((uint16_t)(h >> 16)));
  return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632);
}

#ifndef SPK_L2HINT_K12
#define SPK_L2HINT_K12 (SPK_L2_HINTS ? 2 : 0) /* the KV rows of k_smqa_tc: 2 kv_rows_by_sector, 0 kv_rows_by_line */
#endif
static_assert(SPK_L2HINT_K12 == 0 || SPK_L2HINT_K12 == 2, "K12's KV rows have no other mode");

/* The KV rows of a chunk, copied into shared memory so that each starts at offset 0 of its `kvb` bytes:
 * warp w takes positions w, w + 8, w + 16 and w + 24. A row that is not selected (spos < 0) is zeros, so
 * that its values add nothing. Rows are 4-byte aligned and have up to 528 bytes, so one lies in
 * at most six lines.
 *
 * By the sector: a row of 528 bytes at a multiple of 16, as the model's are, is five lines but only 17
 * sectors of 32 bytes. The rows beside a selected one are other positions, so a thread loads only
 * 16-byte pieces that hold bytes of its row, and their lines leave L2 first (spk_ld_gather16;
 * ADR-013 §5.2). A piece lies on a multiple of 16 in memory, wherever the row starts, and the thread
 * stores the words of it that are the row's. Loads 0 … 3: the first four lines of a row, 32 threads;
 * loads 4 and 5: the fifth and the sixth line of all four rows, eight threads each. */
__device__ __forceinline__ void kv_rows_by_sector(uint32_t* rowsm, const int32_t* spos, const uint8_t* kv, uint32_t kvb, uint32_t warp, uint32_t lane, uint64_t l2_policy) {
  uint4 w[6];
  int32_t at[6]; /* the first byte of a piece, from the start of its row */
#pragma unroll
  for (uint32_t n = 0; n < 6u; n++) {
    const int32_t s = spos[warp + 8u * (n < 4u ? n : lane >> 3)];
    const uintptr_t a = (uintptr_t)(kv + (uint64_t)(s < 0 ? 0 : s) * kvb), a0 = a & ~(uintptr_t)127u;
    const uint32_t piece = (n < 4u ? lane : n * 8u + (lane & 7u)) * 16u;
    at[n] = (int32_t)piece - (int32_t)(a - a0);
    w[n] = s >= 0 && at[n] > -16 && at[n] < (int32_t)kvb ? spk_ld_gather16((const void*)(a0 + piece), l2_policy) : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (uint32_t n = 0; n < 6u; n++) {
    uint32_t* dst = rowsm + (warp + 8u * (n < 4u ? n : lane >> 3)) * (kvb / 4u);
    const uint32_t v[4] = {w[n].x, w[n].y, w[n].z, w[n].w};
#pragma unroll
    for (int32_t j = 0; j < 4; j++) {
      const int32_t b = at[n] + 4 * j;
      if (b >= 0 && b < (int32_t)kvb) dst[b >> 2] = v[j];
    }
  }
}

/* The same by whole lines, a word a thread, without a hint. */
__device__ __forceinline__ void kv_rows_by_line(uint32_t* rowsm, const int32_t* spos, const uint8_t* kv, uint32_t kvb, uint32_t warp, uint32_t lane) {
  int32_t s[4];
  uint32_t o[4], w[4][6];
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) {
    s[i] = spos[warp + 8u * i];
    const uintptr_t a = (uintptr_t)(kv + (uint64_t)(s[i] < 0 ? 0 : s[i]) * kvb), a0 = a & ~(uintptr_t)127u;
    o[i] = (uint32_t)(a - a0);
    const uint32_t nl = (o[i] + kvb + 127u) >> 7;
#pragma unroll
    for (uint32_t l = 0; l < 6u; l++) w[i][l] = (s[i] >= 0 && l < nl) ? ((const uint32_t*)a0)[l * 32u + lane] : 0u;
  }
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) {
    uint32_t* dst = rowsm + (warp + 8u * i) * (kvb / 4u);
#pragma unroll
    for (uint32_t l = 0; l < 6u; l++) {
      const int32_t at = (int32_t)(l * 128u + lane * 4u) - (int32_t)o[i];
      if (at >= 0 && (uint32_t)at < kvb) dst[at >> 2] = w[i][l];
    }
  }
}

/* 16-byte async copy into shared memory with explicit L2 cache policy (sm_121a LDGSTS.BYPASS). */
__device__ __forceinline__ void kv_cp_async16z_cg(void* dst, const void* src, uint32_t n, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
      :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(n), "l"(policy));
}

/* Issue 32 KV rows (each kvb bytes, kvb % 16 == 0, kv 16-byte aligned) asynchronously into rowsm.
 * Bypass L1 (cp.async.cg) so the 28 KiB L1 left beside double-buffered SMEM does not thrash, while
 * prefill uses L2::evict_last (neighbouring query rows reuse the 17 MiB KV cache in GB10's 24 MiB L2)
 * and decode uses the K12 evict_first policy. */
__device__ __forceinline__ void kv_rows_cp_async(uint32_t* rowsm, const int32_t* spos, const uint8_t* kv, uint32_t kvb,
                                                 uint32_t warp, uint32_t lane, uint64_t l2_policy) {
  const uint32_t nq = kvb >> 4, wpr = kvb >> 2;
  const uint32_t body = nq < 32u ? nq : 32u;
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) {
    const uint32_t pp = warp + 8u * i;
    const int32_t s = spos[pp];
    if (lane < body) {
      void* dst = rowsm + pp * wpr + lane * 4u;
      const void* src = kv + (uint64_t)(s < 0 ? 0 : s) * kvb + lane * 16u;
      kv_cp_async16z_cg(dst, src, s >= 0 ? 16u : 0u, l2_policy);
    }
  }
  /* Scale tail (chunk 32 when kvb == 528 for hd == 256): warp 0 copies all 32 rows in one step. */
  if (nq > 32u && warp == 0u) {
    const int32_t s = spos[lane];
    void* dst = rowsm + lane * wpr + 128u;
    const void* src = kv + (uint64_t)(s < 0 ? 0 : s) * kvb + 512u;
    kv_cp_async16z_cg(dst, src, s >= 0 ? 16u : 0u, l2_policy);
  }
}

const uint32_t kPaStride = 40; /* BF16 per head row of the probability fragments: 32 positions + pad */

/* K12, position-major, on the BF16 tensor core: the walk, the chunking, the running softmax and the
 * output records of `k_smqa`, with both products as `mma.m16n8k16` (heads are the 16 rows).
 *
 * Every operand is exact: Q is BF16, and E4M3 keys and values convert to BF16 without rounding.
 * Scores: warp w takes the 8 positions 8(w % 4) … of the chunk and half the channels, (w / 4); a
 * group's scale multiplies that group's sum, and the two halves meet in shared memory. Values:
 * warp w takes channels 32w … 32w + 31. A probability p_s times the value scale of (s, group) is
 * split into a BF16 high part and a BF16 low part, two products, so the weights carry 16 bits.
 * Within a k-step the tensor core's k index 2t, 2t+1, 2t+8, 2t+9 is the physical 4t … 4t+3 (any
 * order of a sum's terms is a valid order for the tensor core), which makes each lane's part of
 * an operand one contiguous load.
 *
 * Double-buffers rowsm[2] + spos[2] + flag[2] when kv and kvb are 16-byte aligned (all hd = 256
 * model layers), overlapping chunk ci + 1's async KV gather with chunk ci's QK + softmax + PV.
 *
 * Needs head_dim a multiple of 32, at most 256; at most 16 heads. Shared: rows[2][32][kvb] |
 * part[2][16][32] f32 | pa[groups][2][16][kPaStride] bf16 | pos[2][32] | run[3][16] | flag[2]. */
__global__ void __launch_bounds__(256, 2) k_smqa_tc(SmqaP p) {
  const bool prefill = p.rows > kSmqaDecodeRows;
  const uint64_t l2_policy = (SPK_L2HINT_K12 != 0 && prefill) ? spk_l2_policy_evict_last() : spk_l2_policy<SPK_L2HINT_K12>();
  spk_pdl_entry();
  extern __shared__ uint32_t smw[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3u;
  const uint32_t r = p.commit ? p.ctl->commit_row : blockIdx.x, blk = blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t hd = p.hd, H = p.heads, ng = (hd + 127u) / 128u, kvb = 2u * hd + 8u * ng, wpr = kvb / 4u;
  const uint32_t rowbuf = kChunk * wpr;
  uint32_t* rowsm_all = smw;
  float* part = (float*)(rowsm_all + 2u * rowbuf);
  uint16_t* pa = (uint16_t*)(part + 2u * kSmqaHeads * kChunk);
  int32_t* spos_all = (int32_t*)(pa + ng * 2u * kSmqaHeads * kPaStride);
  float* run = (float*)(spos_all + 2u * kChunk);
  uint32_t* flag = (uint32_t*)(run + 3u * kSmqaHeads);
  const SpkSlotView* sv = row_at(p.slot, p.slot_stride, r / p.per);
  const uint64_t cap = sv->capacity_tokens;
  const uint8_t* kv = (const uint8_t*)sv->kv_rows[p.kv_layer];
  const bool async_kv = (SPK_L2HINT_K12 != 0) && (kvb & 15u) == 0u && (((uintptr_t)kv) & 15u) == 0u;
  const uint16_t* qr = p.qkv + (uint64_t)r * (H + 2u) * hd;
  const int32_t* sel = p.sel + (uint64_t)r * p.topk;
  const uint32_t nchunks = (p.topk + kChunk - 1u) / kChunk;
  const uint32_t c0 = blk * p.cpb, c1 = c0 + p.cpb < nchunks ? c0 + p.cpb : nchunks;
  const uint32_t nks = hd / 16u, half = nks / 2u, snt = warp & 3u, kh = warp >> 2;

  /* This warp's Q fragments: k-steps kh·half … of rows g8 and g8 + 8 (heads past H are zero). */
  uint32_t qf[8][4];
#pragma unroll
  for (uint32_t j = 0; j < 8u; j++) {
    const uint32_t ks = kh * half + j;
    uint2 lo = make_uint2(0u, 0u), hi = make_uint2(0u, 0u);
    if (j < half) {
      if (g8 < H) lo = *(const uint2*)(qr + g8 * hd + ks * 16u + 4u * t4);
      if (g8 + 8u < H) hi = *(const uint2*)(qr + (g8 + 8u) * hd + ks * 16u + 4u * t4);
    }
    qf[j][0] = lo.x;
    qf[j][1] = hi.x;
    qf[j][2] = lo.y;
    qf[j][3] = hi.y;
  }
  if (tid < kSmqaHeads) {
    run[tid] = -INFINITY;
    run[kSmqaHeads + tid] = 0.0f;
    run[2u * kSmqaHeads + tid] = 0.0f;
  }
  const bool pv = warp * 32u < hd;
  const uint32_t vg = (warp * 32u) / 128u;
  float acc[4][4];
#pragma unroll
  for (uint32_t n = 0; n < 4u; n++)
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) acc[n][i] = 0.0f;

  auto load_spos = [&](uint32_t ci, uint32_t slot) {
    if (warp == 0u) {
      const uint32_t i = ci * kChunk + lane;
      const int32_t s = i < p.topk ? sel[i] : -1;
      const int32_t ok = smqa_row(sv, (s >= 0 && (uint64_t)s < cap) ? s : -1);
      spos_all[slot * kChunk + lane] = ok;
      const uint32_t any = __ballot_sync(0xFFFFFFFFu, ok >= 0);
      if (lane == 0u) flag[slot] = any;
    }
  };

  if (c0 < c1) {
    load_spos(c0, 0u);
    __syncthreads();
    if (async_kv && flag[0] != 0u) {
      kv_rows_cp_async(rowsm_all, spos_all, kv, kvb, warp, lane, l2_policy);
      cp_commit();
    }
    if (c0 + 1u < c1) load_spos(c0 + 1u, 1u);
  }

  for (uint32_t ci = c0; ci < c1; ci++) {
    const uint32_t cur = (ci - c0) & 1u, nxt = cur ^ 1u;
    uint32_t* rowsm = rowsm_all + cur * rowbuf;
    int32_t* spos = spos_all + cur * kChunk;
    if (async_kv) {
      if (flag[cur] != 0u) cp_wait<0>();
      __syncthreads();
      if (ci + 1u < c1 && flag[nxt] != 0u) {
        kv_rows_cp_async(rowsm_all + nxt * rowbuf, spos_all + nxt * kChunk, kv, kvb, warp, lane, l2_policy);
        cp_commit();
      }
    } else {
      __syncthreads();
      if (flag[cur] != 0u) {
        if constexpr (SPK_L2HINT_K12 != 0) {
          kv_rows_by_sector(rowsm, spos, kv, kvb, warp, lane, l2_policy);
        } else {
          kv_rows_by_line(rowsm, spos, kv, kvb, warp, lane);
        }
        __syncthreads();
      }
    }
    if (flag[cur] == 0u) {
      __syncthreads();
      if (ci + 2u < c1) load_spos(ci + 2u, cur);
      continue;
    }

    /* Scores of positions 8·snt …, channels of k-steps kh·half …: one sum per scale group. */
    {
      float sg[2][4];
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++) sg[0][i] = sg[1][i] = 0.0f;
      const uint32_t* krow = rowsm + (snt * 8u + g8) * wpr;
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) {
        if (j < half) {
          const uint32_t ks = kh * half + j;
          const uint32_t w = krow[ks * 4u + t4];
          const uint32_t b0 = e4m3x2_to_bf16x2(w & 0xFFFFu), b1 = e4m3x2_to_bf16x2(w >> 16);
          if (ks < 8u) mma_bf16_acc(sg[0], qf[j], b0, b1);
          else mma_bf16_acc(sg[1], qf[j], b0, b1);
        }
      }
      /* c[0], c[1]: head g8, positions 2·t4 + {0, 1}; c[2], c[3]: head g8 + 8. */
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++) {
        const uint32_t pp = snt * 8u + 2u * t4 + (i & 1u), h = g8 + 8u * (i >> 1);
        const uint32_t* row = rowsm + pp * wpr + hd / 2u;
        float v = __fmul_rn(sg[0][i], __uint_as_float(row[0]));
        if (ng > 1u) v = __fmaf_rn(sg[1][i], __uint_as_float(row[1]), v);
        part[(kh * kSmqaHeads + h) * kChunk + pp] = v;
      }
    }
    __syncthreads();

    /* The chunk joins the running softmax: warp w takes heads 2w and 2w + 1, a lane one position.
     * Weights: e · (value scale of the position's group), as BF16 high and low parts. */
    {
      const bool ok = spos[lane] >= 0;
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t hh = 2u * warp + k;
        const float s = ok ? __fmul_rn(__fadd_rn(part[hh * kChunk + lane], part[(kSmqaHeads + hh) * kChunk + lane]), p.scale) : -INFINITY;
        const float m0 = run[hh], z0 = run[kSmqaHeads + hh];
        const float m1 = fmaxf(m0, warp_max(s));
        const float e = s == -INFINITY ? 0.0f : expf(__fsub_rn(s, m1));
        const float z = warp_add(e);
        const float f = m0 == -INFINITY ? 0.0f : expf(__fsub_rn(m0, m1));
        for (uint32_t g = 0; g < ng; g++) {
          const float wt = e > 0.0f ? __fmul_rn(e, __uint_as_float(rowsm[lane * wpr + hd / 2u + ng + g])) : 0.0f;
          const uint16_t whi = f32_to_bf16(wt);
          const uint16_t wlo = f32_to_bf16(__fsub_rn(wt, bf16_to_f32(whi)));
          pa[((g * 2u + 0u) * kSmqaHeads + hh) * kPaStride + lane] = whi;
          pa[((g * 2u + 1u) * kSmqaHeads + hh) * kPaStride + lane] = wlo;
        }
        if (lane == 0) {
          run[hh] = m1;
          run[kSmqaHeads + hh] = __fmaf_rn(z0, f, z);
          run[2u * kSmqaHeads + hh] = f;
        }
      }
    }
    __syncthreads();
    /* spos[cur] and flag[cur] are dead for chunk ci; prefetch ci + 2 while PV executes. */
    if (ci + 2u < c1) load_spos(ci + 2u, cur);

    /* Σ_s w_s · V_s for channels 32·warp …: two k-steps of 16 positions, high and low parts. */
    if (pv) {
      float d[4][4];
#pragma unroll
      for (uint32_t n = 0; n < 4u; n++)
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) d[n][i] = 0.0f;
      const uint8_t* vb = (const uint8_t*)rowsm + hd + warp * 32u + g8;
#pragma unroll
      for (uint32_t ks = 0; ks < 2u; ks++) {
        const uint32_t p0 = ks * 16u + 4u * t4;
        uint32_t ahi[4], alo[4];
        {
          const uint16_t* ph = pa + ((vg * 2u + 0u) * kSmqaHeads) * kPaStride + p0;
          const uint16_t* pl = pa + ((vg * 2u + 1u) * kSmqaHeads) * kPaStride + p0;
          const uint2 h0 = *(const uint2*)(ph + g8 * kPaStride), h1 = *(const uint2*)(ph + (g8 + 8u) * kPaStride);
          const uint2 l0 = *(const uint2*)(pl + g8 * kPaStride), l1 = *(const uint2*)(pl + (g8 + 8u) * kPaStride);
          ahi[0] = h0.x;
          ahi[1] = h1.x;
          ahi[2] = h0.y;
          ahi[3] = h1.y;
          alo[0] = l0.x;
          alo[1] = l1.x;
          alo[2] = l0.y;
          alo[3] = l1.y;
        }
#pragma unroll
        for (uint32_t n = 0; n < 4u; n++) {
          const uint8_t* v = vb + n * 8u + (uint64_t)p0 * kvb;
          const uint32_t b0 = e4m3x2_to_bf16x2((uint32_t)v[0] | ((uint32_t)v[kvb] << 8));
          const uint32_t b1 = e4m3x2_to_bf16x2((uint32_t)v[2u * kvb] | ((uint32_t)v[3u * kvb] << 8));
          mma_bf16_acc(d[n], ahi, b0, b1);
          mma_bf16_acc(d[n], alo, b0, b1);
        }
      }
      const float f0 = run[2u * kSmqaHeads + g8], f1 = run[2u * kSmqaHeads + g8 + 8u];
#pragma unroll
      for (uint32_t n = 0; n < 4u; n++) {
        acc[n][0] = __fmaf_rn(acc[n][0], f0, d[n][0]);
        acc[n][1] = __fmaf_rn(acc[n][1], f0, d[n][1]);
        acc[n][2] = __fmaf_rn(acc[n][2], f1, d[n][2]);
        acc[n][3] = __fmaf_rn(acc[n][3], f1, d[n][3]);
      }
    }
  }

  /* c[0], c[1]: head g8, channels 32·warp + 8n + 2·t4 + {0, 1}; c[2], c[3]: head g8 + 8. */
  if (p.nblk == 1u) {
    if (pv) {
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t h = g8 + 8u * k;
        if (h >= H) continue;
        const float z = run[kSmqaHeads + h];
        uint32_t* o = (uint32_t*)(p.out + (uint64_t)r * H * hd + h * hd + warp * 32u + 2u * t4);
#pragma unroll
        for (uint32_t n = 0; n < 4u; n++) {
          const float a = z > 0.0f ? acc[n][2u * k] / z : 0.0f, b = z > 0.0f ? acc[n][2u * k + 1u] / z : 0.0f;
          o[n * 4u] = (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
        }
      }
    }
    return;
  }
  float* rec = p.parts + (uint64_t)blockIdx.x * smqa_row_floats(H, hd, p.nblk);
  if (tid < H) {
    float* hdr = rec + ((uint64_t)tid * p.nblk + blk) * 2u;
    hdr[0] = run[tid];
    hdr[1] = run[kSmqaHeads + tid];
  }
  if (pv) {
    const uint32_t hdp = (hd + 31u) & ~31u;
    float* pr = rec + smqa_hdr_floats(H, p.nblk) + (uint64_t)blk * H * hdp + warp * 32u + 2u * t4;
#pragma unroll
    for (uint32_t k = 0; k < 2u; k++) {
      const uint32_t h = g8 + 8u * k;
      if (h >= H) continue;
#pragma unroll
      for (uint32_t n = 0; n < 4u; n++) {
        *(float2*)(pr + h * hdp + n * 8u) = make_float2(acc[n][2u * k], acc[n][2u * k + 1u]);   /* whole 32-byte sectors */
      }
    }
  }
}

/* K12, second launch when rows were split: one block per (row, head) combines the blocks' partial
 * sums in block order. Shared: m → weight [nblk] | z [nblk] | red[16]. */
__global__ void __launch_bounds__(256) k_smqa_merge(SmqaP p) {
  spk_pdl_entry();
  extern __shared__ float sm[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : blockIdx.x, hh = blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t hd = p.hd, H = p.heads, nb = p.nblk, hdp = (hd + 31u) & ~31u;
  const float* rec = p.parts + (uint64_t)blockIdx.x * smqa_row_floats(H, hd, nb);
  const float* hdr = rec + (uint64_t)hh * nb * 2u;
  const float* part = rec + smqa_hdr_floats(H, nb) + (uint64_t)hh * hdp;
  float* wgt = sm;
  float* zs = wgt + nb;
  float* red = zs + nb;
  float mx = -INFINITY;
  for (uint32_t b = tid; b < nb; b += 256u) {
    const float m = hdr[b * 2u], z = hdr[b * 2u + 1u];
    wgt[b] = m;
    zs[b] = z;
    if (z > 0.0f) mx = fmaxf(mx, m);
  }
  mx = warp_max(mx);
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
  for (uint32_t w = 1; w < (blockDim.x >> 5); w++) mx = fmaxf(mx, red[w]);
  float z = 0.0f;
  for (uint32_t b = tid; b < nb; b += 256u) {
    const float w = zs[b] > 0.0f ? expf(__fsub_rn(wgt[b], mx)) : 0.0f;
    wgt[b] = w;
    z = __fmaf_rn(w, zs[b], z);
  }
  z = warp_add(z);
  if (lane == 0) red[8u + warp] = z;
  __syncthreads();
  z = 0.0f;
  for (uint32_t w = 0; w < (blockDim.x >> 5); w++) z = __fadd_rn(z, red[8u + w]);
  if (tid < hd) {
    float acc = 0.0f;
    if (z > 0.0f) {
      /* Sixteen blocks' partial sums in flight at a time (one at a time, the kernel was nb round
       * trips to memory long); they join in block order. */
      const uint64_t step = (uint64_t)H * hdp;
      for (uint32_t b0 = 0; b0 < nb; b0 += 16u) {
        float v[16];
#pragma unroll
        for (uint32_t i = 0; i < 16u; i++) v[i] = b0 + i < nb ? part[(b0 + i) * step + tid] : 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
          const float w = b0 + i < nb ? wgt[b0 + i] : 0.0f;
          if (w != 0.0f) acc = __fmaf_rn(w, v[i], acc);
        }
      }
      acc = acc / z;
    }
    p.out[(uint64_t)r * H * hd + (uint64_t)hh * hd + tid] = f32_to_bf16(acc);
  }
}

constexpr uint32_t kSlotLayers = sizeof(SpkSlotView::kv_rows) / sizeof(void*); /* KV layers a slot has pointers for */

}  // namespace

extern "C" SpkStatus spk_k_dsa_index(SpkRt* rt, const SpkDsaIndexArgs* a) {
  SPK_ARGS(rt, a, "K11");
  SPK_REQUIRE(rt, a->slot, "K11: DSA needs the active-slot record");
  SPK_REQUIRE(rt, a->rows > 0 && a->head_dim > 0 && a->idx_dim > 0 && a->idx_heads > 0, "K11: empty geometry");
  SPK_REQUIRE(rt, a->kv_layer < kSlotLayers, "K11: KV layer %u; a slot has %u", a->kv_layer, kSlotLayers);
  const bool commit = a->row_sel == SPK_ROWS_COMMIT, batch = a->entry_rows != 0;
  SPK_REQUIRE(rt, !(commit || a->from_ctl) || a->ctl, "K11: null ctl");
  if (batch) {
    SPK_REQUIRE(rt, !commit && a->rows % a->entry_rows == 0 && a->rows / a->entry_rows <= SPK_MAX_ENTRIES,
                "K11: %u rows are not up to %u whole entries of %u", a->rows, (uint32_t)SPK_MAX_ENTRIES, a->entry_rows);
    SPK_REQUIRE(rt, !(a->ops & SPK_DSA_TOPK) || a->rows <= a->scores_rows, "K11: the scores scratch holds %u rows, the batch has %u", a->scores_rows, a->rows);
  }
  if (a->head_dim > kMaxHeadDim || a->head_dim % 4u != 0 || a->idx_dim % 4u != 0 || a->idx_heads > kMaxIdxHeads || a->idx_dim > kMaxIdx - a->idx_heads)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: head_dim %u, idx_dim %u or idx_heads %u is outside what the kernel handles", a->head_dim, a->idx_dim, a->idx_heads);
  DsaP p = {};
  p.qkv = (const uint16_t*)a->qkv;
  p.x = (const uint16_t*)a->x;
  p.q_idx = (const uint16_t*)a->q_idx;
  p.wkp = (const uint16_t*)a->wk_wp.dev;
  p.q_norm = (const uint16_t*)a->q_norm;
  p.k_norm = (const uint16_t*)a->k_norm;
  {
    /* Resolved here: a kernel must not add a scaled parameter to a pointer parameter (common.cuh). */
    const bool packed = (a->ops & SPK_DSA_PACKED_NORMS) != 0;
    const uint64_t both = (uint64_t)a->wk_wp.k + a->idx_dim;
    p.q_bias = p.q_norm ? p.q_norm + (packed ? both : (uint64_t)a->wk_wp.k) : nullptr;
    p.k_bias = p.k_norm ? p.k_norm + (packed ? both : (uint64_t)a->idx_dim) : nullptr;
  }
  p.head_w = (float*)a->head_w;
  p.x_ln = (uint16_t*)a->x_ln;
  p.sel = (int32_t*)a->sel;
  p.from = (const int32_t*)a->x;
  p.window = a->window;
  p.scores = (float*)a->scores;
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.ctl_stride = sizeof(SpkStepCtl);
  p.slot_stride = sizeof(SpkSlotView);
  p.per = batch ? a->entry_rows : kOneEntry;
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
  /* The scan keeps a span of key records in shared memory next to q (up to 8 KB a row): 256
   * positions of up to 160 bytes, or 128 of up to 260. */
  p.span = 256u * (a->idx_dim + 4u) <= 40u * 1024u ? 256u : 128u;
  SPK_REQUIRE(rt, (1u << SPK_KV_PAGE_SHIFT) % p.span == 0, "K11: a KV page of %u positions is not whole scan spans of %u", 1u << SPK_KV_PAGE_SHIFT, p.span);
  const uint32_t blocks = commit ? 1u : a->rows;
  if (a->ops & SPK_DSA_EXTEND) {
    SPK_REQUIRE(rt, a->ops == SPK_DSA_EXTEND && a->from_ctl == 1u && !commit && (batch ? a->entry_rows : a->rows) == 1u && a->window > 0 && a->start_position < SPK_DSA_EXTRA,
                "K11: extend takes a row per entry, a window and a draft's position");
    SPK_REQUIRE(rt, p.qkv && p.from && p.sel && a->topk > 0, "K11: extend: null buffer");
    spk_launch(rt, k_dsa_extend, a->rows, 256, 0, p);
    return spk_launched(rt, "K11 dsa_extend");
  }
  if (a->ops & SPK_DSA_APPEND) {
    if (a->wk_wp.format != SPK_FMT_RAW_BF16) return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: wk_wp format %u (the kernel reads RAW_BF16)", a->wk_wp.format);
    SPK_REQUIRE(rt, a->wk_wp.n == a->idx_dim + a->idx_heads && p.d > 0, "K11: wk_wp must have idx_dim + idx_heads rows");
    SPK_REQUIRE(rt, p.qkv && p.x && p.wkp && p.q_norm && p.k_norm && p.head_w && p.x_ln, "K11: append: null buffer");
    SPK_REQUIRE(rt, (((uintptr_t)p.x | (uintptr_t)p.wkp) & 3u) == 0, "K11: x and wk_wp must be 4-byte aligned");
    if (p.d % 64u != 0) return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: d_model %u is not a multiple of 64 (the indexer projection reads whole lines)", p.d);
    /* The projection's outputs pass through the scores scratch, as many rows at a time as it holds. */
    const uint32_t nout = a->idx_dim + a->idx_heads;
    const uint64_t cap = p.scores ? (uint64_t)a->scores_rows * a->scores_stride / nout : 0;
    SPK_REQUIRE(rt, cap > 0, "K11: the CUDA append needs the scores scratch (at least idx_dim + idx_heads floats)");
    for (uint32_t first = 0; first < blocks; first += (uint32_t)(cap < blocks ? cap : blocks)) {
      p.first = first;
      p.group = (uint32_t)(blocks - first < cap ? blocks - first : cap);
      if (!commit && (batch || !a->from_ctl) && p.group >= kDotRows && kDotRows * p.d * 2u <= 48u * 1024u)
        spk_launch(rt, k_dsa_dots_rows, dim3((nout + 7u) / 8u, (p.group + kDotRows - 1u) / kDotRows), 256, kDotRows * p.d * 2u, p);
      else
        spk_launch(rt, k_dsa_dots, dim3((nout + 7u) / 8u, p.group), 256, p.d * 2u, p);
      SPK_TRY(spk_launched(rt, "K11 dsa_dots"));
      spk_launch(rt, k_dsa_append, p.group, 256, 0, p);
      SPK_TRY(spk_launched(rt, "K11 dsa_append"));
    }
  }
  if (a->ops & SPK_DSA_TOPK) {
    SPK_REQUIRE(rt, p.q_idx && p.head_w && p.sel && a->topk > 0, "K11: top-k: null buffer");
    SPK_REQUIRE(rt, p.scores && a->scores_stride > 0 && a->scores_rows > 0, "K11: the CUDA top-k needs the scores scratch (scores_rows × scores_stride floats)");
    const bool step = commit || a->from_ctl;
    const bool scan_rows_fit = !batch && !commit && !a->from_ctl && a->idx_heads == kTileHeads && a->idx_dim == kTileDim && p.span == kTileSpan && ((uintptr_t)p.q_idx & 3u) == 0;
    if (scan_rows_fit) {
      static bool allowed = false;
      if (!allowed) {
        SPK_CUDA(rt, cudaFuncSetAttribute(k_dsa_scan_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kScanRowsSmem));
        allowed = true;
      }
    }
    /* Prefill knows its positions: a group whose rows all see at most topk positions needs no scan.
     * Keep full scores_rows groups so k_dsa_scan_rows keeps full wave occupancy, and switch to 2-read
     * 2-block/SM k_dsa_select_prefill beyond 4,608 visible tokens where 2 reads beat 5-read radix. */
    for (uint32_t first = 0; first < blocks; first += a->scores_rows) {
      p.first = first;
      p.group = blocks - first < a->scores_rows ? blocks - first : a->scores_rows;
      const uint64_t chunk_vis = a->start_position + (uint64_t)first + (uint64_t)p.group;
      const bool tc_eligible = scan_rows_fit && p.group >= 64u && p.group <= 256u && a->topk == 2048u && chunk_vis > kTcMinVis;
      const uint32_t cert_off = ((uint32_t)chunk_vis + 3u) & ~3u;
      const bool use_tc = tc_eligible && chunk_vis <= p.stride && p.stride >= cert_off + 8u && (p.stride & 3u) == 0u;
      if (use_tc) {
        p.window = cert_off;
        SPK_CUDA(rt, cudaMemsetAsync(p.scores + cert_off + 4u, 0, sizeof(DsaTcGlobal), spk_stream(rt)));
        spk_launch(rt, k_dsa_scan_tc, (uint32_t)rt->sm_count * 2u, 256, kTcScanSmem, p);
        SPK_TRY(spk_launched(rt, "K11 dsa_scan_tc"));
        spk_launch(rt, k_dsa_select_tc, p.group, kSelWarps * 32u, kTcSelSmem, p);
        SPK_TRY(spk_launched(rt, "K11 dsa_select_tc"));
#ifdef __CUDACC__
        spk_launch_alone(rt, k_dsa_tc_repair, p.group, 256, 0, p);
#else
        spk_launch(rt, k_dsa_tc_repair, p.group, 256, 0, p);
#endif
        SPK_TRY(spk_launched(rt, "K11 dsa_tc_repair"));
        continue;
      }
      if (a->from_ctl || commit || chunk_vis > a->topk) {
        /* As many rows per copy as an entry has, up to four, when their q fits next to the keys in
         * the default 48 KB. A window on its own fills the device with one row a copy. */
        const size_t keys = (size_t)p.span * (a->idx_dim + 4u), row = (size_t)a->idx_heads * (a->idx_dim + 1u) * 4u;
        const uint32_t own = batch ? a->entry_rows : p.group, grid = (uint32_t)rt->sm_count * 2u;
        uint32_t per = own >= 4u ? 4u : batch ? own : 1u;
        while (per > 1u && keys + per * row > 48u * 1024u) per--;
        if (scan_rows_fit && p.group >= kScanRows) { /* the same scores, for the rows of a prefill */
          spk_launch(rt, k_dsa_scan_rows, (uint32_t)rt->sm_count, 256, kScanRowsSmem, p);
        } else if (step && a->idx_heads == kTileHeads && a->idx_dim == kTileDim && p.span == kTileSpan) {
          spk_launch(rt, k_dsa_scan_step, grid, 256, scan_step_smem(own < kStepRows ? own : kStepRows), p);
        } else {
          void (*const scan)(DsaP) = per == 4u ? k_dsa_scan<4> : per == 3u ? k_dsa_scan<3> : per == 2u ? k_dsa_scan<2> : k_dsa_scan<1>;
          spk_launch(rt, scan, grid, 256, keys + per * row, p);
        }
        SPK_TRY(spk_launched(rt, "K11 dsa_index_topk scan"));
      }
      if (step && sel_step_smem(a->topk) <= 48u * 1024u) {
        spk_launch(rt, k_dsa_select_step, p.group, kSelWarps * 32u, sel_step_smem(a->topk), p);
      } else if (!step && chunk_vis > 4608u && sel_pf_smem(a->topk) <= 48u * 1024u) {
        spk_launch(rt, k_dsa_select_prefill, p.group, kSelWarps * 32u, sel_pf_smem(a->topk), p);
      } else {
        spk_launch(rt, k_dsa_select, p.group, kSelWarps * 32u, 0, p);
      }
      SPK_TRY(spk_launched(rt, "K11 dsa_index_topk select"));
    }
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_k_smqa_attend(SpkRt* rt, const SpkSmqaArgs* a) {
  SPK_ARGS(rt, a, "K12");
  SPK_REQUIRE(rt, a->slot, "K12: SMQA needs the active-slot record");
  SPK_REQUIRE(rt, a->rows > 0 && a->heads > 0 && a->head_dim > 0 && a->topk > 0 && a->qkv && a->sel && a->out, "K12: empty geometry or null buffer");
  SPK_REQUIRE(rt, a->kv_layer < kSlotLayers, "K12: KV layer %u; a slot has %u", a->kv_layer, kSlotLayers);
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, !commit || a->ctl, "K12: null ctl");
  SPK_REQUIRE(rt, a->entry_rows == 0 || (!commit && a->rows % a->entry_rows == 0), "K12: %u rows are not whole entries of %u", a->rows, a->entry_rows);
  if (a->head_dim % 4u != 0 || a->head_dim > kMaxHeadDim || a->heads > kSmqaHeads)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K12: %u heads of %u are outside what the kernel handles (at most %u heads of at most %u, a multiple of 4)",
                    a->heads, a->head_dim, kSmqaHeads, kMaxHeadDim);
  const uint32_t ng = (a->head_dim + 127u) / 128u, kvb = 2u * a->head_dim + 8u * ng;
  const uint32_t rows = commit ? 1u : a->rows, nchunks = (a->topk + kChunk - 1u) / kChunk;
  /* Blocks per row: what fills the device's block slots (two of these blocks fit an SM) and what
   * `parts` holds. Many rows fill the device by themselves: one block each, no second launch.
   * A decode window (the sampled row and up to kSmqaDecodeRows − 1 drafts) is split as one row is:
   * the split is the order of a row's sums, and a row verified in a window has to come out as it
   * does alone at K = 0 (G-X1). For the same reason an entry of a batch is split as if it were the
   * whole call. */
  const uint32_t own = a->entry_rows ? a->entry_rows : rows;
  const uint32_t wide = (uint32_t)rt->sm_count * 2u / (own <= kSmqaDecodeRows ? 1u : own);
  uint32_t nblk = !a->parts ? 1u : (wide < nchunks ? wide : nchunks);
  while (nblk > 1u && (uint64_t)own * smqa_row_floats(a->heads, a->head_dim, nblk) > a->parts_floats) nblk--;
  if (nblk < 1u) nblk = 1u;
  const uint32_t cpb = (nchunks + nblk - 1u) / nblk;
  nblk = (nchunks + cpb - 1u) / cpb;
  SPK_REQUIRE(rt, nblk == 1u || (uint64_t)rows * smqa_row_floats(a->heads, a->head_dim, nblk) <= a->parts_floats,
              "K12: parts holds %u floats, too few for the batch's %u rows", a->parts_floats, rows);
  SmqaP p = {};
  p.qkv = (const uint16_t*)a->qkv;
  p.sel = (const int32_t*)a->sel;
  p.out = (uint16_t*)a->out;
  p.parts = (float*)a->parts;
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.slot_stride = sizeof(SpkSlotView);
  p.per = a->entry_rows ? a->entry_rows : kOneEntry;
  p.scale = 1.0f / sqrtf((float)a->head_dim);
  p.rows = a->rows;
  p.kv_layer = a->kv_layer;
  p.heads = a->heads;
  p.hd = a->head_dim;
  p.topk = a->topk;
  p.commit = commit ? 1u : 0u;
  p.nblk = nblk;
  p.cpb = cpb;
  if (a->head_dim % 32u == 0) {
    SPK_REQUIRE(rt, (((uintptr_t)p.qkv | (uintptr_t)p.parts) & 7u) == 0 && ((uintptr_t)p.out & 3u) == 0,
                "K12: qkv and parts must be 8-byte aligned, out 4-byte aligned");
    static bool allowed = false;
    if (!allowed) {
      SPK_CUDA(rt, cudaFuncSetAttribute(k_smqa_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
      allowed = true;
    }
    const size_t shared = ((size_t)2u * kChunk * (kvb / 4u) + 2u * kSmqaHeads * kChunk + (size_t)ng * kSmqaHeads * kPaStride + 2u * kChunk + 3u * kSmqaHeads + 4u) * 4u;
    spk_launch(rt, k_smqa_tc, dim3(rows, nblk), 256, shared, p);
  } else {
    const size_t shared = ((size_t)kChunk * (kvb / 4u) + kSmqaHeads * 256u + kSmqaHeads * kChunk + (size_t)ng * kChunk * kSmqaHeads + kChunk + 3u * kSmqaHeads + 2u) * 4u;
    spk_launch(rt, k_smqa, dim3(rows, nblk), 256, shared, p);
  }
  SPK_TRY(spk_launched(rt, "K12 smqa_attend"));
  if (nblk > 1u) {
    spk_launch(rt, k_smqa_merge, dim3(rows, a->heads), 256, ((size_t)nblk * 2u + 16u) * 4u, p);
    SPK_TRY(spk_launched(rt, "K12 smqa_attend merge"));
  }
  return SPK_OK;
}

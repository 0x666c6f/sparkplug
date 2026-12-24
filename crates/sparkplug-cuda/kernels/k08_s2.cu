/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): the packed scales of MXFP4 experts.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k08_s2.cu — K08 over experts whose scales are packed (MXFP4-S2, k08_s2.cuh; ADR-013 §4), and the kernels
 * that pack them when a model is loaded.
 *
 * An expert is 3,342,336 bytes, 196,608 of them scales. Packed, a call reads 58,112 bytes of scales: 4.1%
 * less of an expert, and every weight has the scale it had. The codes are read as k06_experts.cu reads
 * them:
 *
 *   k_s2_line   a step's rows (kDraftRows): k_expert_line<X_MXFP4>, for this geometry alone. A warp
 *               held three or four lines of scales and took a scale by one shuffle a code line; here it
 *               holds one line and shuffles once or twice a row (W1), four times (W2: a row is sixteen
 *               code lines).
 *   k_s2_wide   more rows, and prefill: k_expert<X_MXFP4, STAGE, 4>. Each lane read two scale bytes a
 *               group, one request each; here it reads the scales of its two rows at the start of a tile.
 *
 * Both add up what those kernels add up, in their order, and an exponent is the same number however it is
 * stored: h, y and out are theirs bit for bit.
 *
 * SpkWeight.aux of an MXFP4 tensor says where the S2 planes are: 0, nowhere (k06_experts.cu); the address of
 * the first record's W1 scale plane, in place of those planes; any other, side by side in a buffer of their
 * own. spk_rt_s2_pack makes them.
 *
 * The records of an MXFP4_S2 tensor (format 22; ADR-013 §4.2) come with theirs, `aux` bytes into each record.
 * They have both scale planes as well, and W1's far rows are read from there and not from a list in the S2
 * plane: that is all that FMT, X_MXFP4 or X_MXFP4_S2, changes in W1's kernels. W2's read either format as they
 * are, and there is one of each, with FMT = X_MXFP4. */
#include "k06_experts.cuh"

#include "k08_s2.cuh"
#include "sparkplug_s2.h"

namespace {

using namespace s2;

/* Three of k06_experts.cu's functions: the FP16 pair of an MXFP4 byte, the value of an exponent, the sum
 * over a warp. */
__device__ __forceinline__ uint32_t code_pair(uint32_t b) {
  const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 7u) << 4) | ((b & 0x70u) << 8));
  return mag | ((b & 8u) << 12) | ((b & 0x80u) << 24);
}
__device__ __forceinline__ float scale_of(uint32_t e) { return __uint_as_float(scale_bits(e)); }
__device__ __forceinline__ float sum_of_warp(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

struct S2P {
  ExpP e;                /* the stage, as for the kernels of k06_experts.cu */
  const uint8_t* plane;  /* the S2 plane of record 0 … */
  uint64_t plane_stride; /* … and the bytes from one to the next */
};

/* The items of a stage: every `cap` routes of a group are `subs` items. pre[2g], pre[2g + 1]: the items
 * and routes before group g. Returns the items. */
__device__ __forceinline__ uint32_t list_items(const ExpP& p, uint32_t* pre, uint32_t size, uint32_t cap, uint32_t subs) {
  uint32_t items = 0, entries = 0;
  for (uint32_t gi = 0; gi < size; gi++) {
    pre[2u * gi] = items;
    pre[2u * gi + 1u] = entries;
    const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
    items += (c + cap - 1u) / cap * subs;
    entries += c;
  }
  pre[2u * size] = items;
  pre[2u * size + 1u] = entries;
  return items;
}

struct Work {
  uint32_t expert, sub, ent0, n_ent; /* the matrix, the item's rows of it, its routes */
};

__device__ __forceinline__ Work work_of(const ExpP& p, const uint32_t* pre, uint32_t size, uint32_t cap, uint32_t subs, uint32_t item) {
  uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
  while (hi - gi > 1u) {
    const uint32_t mid = (gi + hi) / 2u;
    if (pre[2u * mid] <= item) {
      gi = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t local = item - pre[2u * gi];
  Work w;
  w.sub = local % subs;
  w.ent0 = pre[2u * gi + 1u] + local / subs * cap;
  w.n_ent = min(cap, pre[2u * gi + 3u] - w.ent0);
  w.expert = (uint32_t)p.g_expert[gi];
  return w;
}

/* W1's far rows: whether records of the format still have the scale plane they are read from. */
template <int FMT>
constexpr bool kKept = FMT == X_MXFP4_S2;

/* A stage of an expert as whole lines: k_expert_line<X_MXFP4, STAGE, EP, 1> (see there), whose steps and
 * sums these are. STAGE 1: an item is 64 rows of W1 for up to EP routes, a warp takes 16 rows. STAGE 2: 16
 * rows of W2 for one route, a warp takes 4. Shared, 4-byte words:
 * xs[EP][4][KW] | rs[EP][OUT] | red[EP][OUT] | slots[EP] | take | pre[2 · (maxg + 1)]. */
template <int FMT, int STAGE, uint32_t EP>
__global__ void __launch_bounds__(128) k_s2_line(S2P s) {
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr uint32_t K = STAGE == 1 ? kLat : kMid, RW = STAGE == 1 ? 16u : 4u, OUT = 4u * RW;
  constexpr uint32_t SUBS = (STAGE == 1 ? kMid : kLat) / OUT;
  constexpr uint32_t KW = K / 8u, LR = KW / 32u; /* code words and code lines of a row */
  const ExpP& p = s.e;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  const bool diag = tq == (q >> 1);
  uint32_t* const xs = smem;
  float* const rs = (float*)(xs + EP * 4u * KW);
  float* const red = rs + EP * OUT;
  uint32_t* const slots = (uint32_t*)(red + EP * OUT);
  uint32_t* const take = slots + EP; /* the block's next item */
  uint32_t* const pre = take + 1;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);

  if (tid == 0) {
    const uint32_t items = list_items(p, pre, size, EP, SUBS);
    /* As few rounds as the grid allows, every one as wide as the others. */
    const uint32_t rounds = (items + gridDim.x - 1u) / gridDim.x, active = rounds ? (items + rounds - 1u) / rounds : 0u;
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = blockIdx.x < active ? atomicAdd(p.next, 1u) : 0xFFFFFFFFu;
  }
  if (STAGE == 1 && blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * kLat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    const Work it = work_of(p, pre, size, EP, SUBS, item);
    uint32_t live = 0u; /* the item's routes that are inside the window */
#pragma unroll
    for (uint32_t j = 0; j < EP; j++) {
      if (j < it.n_ent && it.expert < p.n_experts) {
        const uint32_t t = (uint32_t)p.g_token[it.ent0 + j], sl = (uint32_t)p.g_slot[it.ent0 + j];
        if (t < p.rows && sl < p.top_k) live |= 1u << j;
      }
    }
    if (!live) {
      __syncthreads();
      if (tid == 0) take[0] = atomicAdd(p.next, 1u);
      __syncthreads();
      continue;
    }
    const uint8_t* const rec = p.rec + (uint64_t)it.expert * p.stride;
    const uint8_t* const plane = s.plane + (uint64_t)it.expert * s.plane_stride;
    const uint32_t r_a = it.sub * OUT + warp * RW;
    const uint32_t* const cl = (const uint32_t*)(rec + p.off_codes) + r_a * KW + lane;
    /* The warp's line of packed scales (W1: sixteen words; W2: the deltas of four rows) and its first code
     * lines are on their way while the block stages the activations. */
    const uint32_t sw = K06_LDW((const uint32_t*)(plane + (STAGE == 1 ? 0u : kDeltas)) + r_a * (32u / RW) + lane);
    const uint32_t bases = STAGE == 2 ? __ldg((const uint32_t*)(plane + kBases) + r_a / 4u) : 0u;
    uint32_t n0 = K06_LDW(cl), n1 = K06_LDW(cl + KW);
#pragma unroll
    for (uint32_t j = 0; j < EP; j++) {
      if ((live >> j) & 1u) {
        const uint64_t slot = (uint64_t)p.g_token[it.ent0 + j] * p.top_k + (uint32_t)p.g_slot[it.ent0 + j];
        const uint32_t* const x32 = (const uint32_t*)p.x + (STAGE == 1 ? (uint64_t)p.g_token[it.ent0 + j] : slot) * (K / 2u);
        uint32_t* const xj = xs + j * 4u * KW;
        for (uint32_t i = tid; i < K / 2u; i += 128u) xj[(i % 4u) * KW + i / 4u] = x32[i];
        if (tid == 0) slots[j] = (uint32_t)slot;
      }
    }
    __syncthreads();

    for (uint32_t r = 0; r < RW; r += 2u) {
      /* The exponents of the lane's quad in rows r, r + 1: W1, those of its three groups; W2, the deltas of
       * its sixteen. */
      uint32_t ex[2], base[2];
#pragma unroll
      for (uint32_t h = 0; h < 2u; h++) {
        if (STAGE == 1) {
          const uint32_t lo = __shfl_sync(0xFFFFFFFFu, sw, 2u * (r + h)), hi = __shfl_sync(0xFFFFFFFFu, sw, 2u * (r + h) + 1u);
          base[h] = 0u;
          if (hi & kFar) {
            const uint8_t* const o = w1_far<kKept<FMT>>(plane, r_a + r + h, lo) + q;
            ex[h] = (uint32_t)__ldg(o) | (uint32_t)__ldg(o + 8) << 8 | (uint32_t)__ldg(o + 16) << 16;
          } else {
            ex[h] = w1_three(lo, hi, q);
          }
        } else {
          base[h] = (bases >> (8u * (r + h))) & 255u;
          ex[h] = 0u;
#pragma unroll
          for (uint32_t i = 0; i < 4u; i++) ex[h] = w2_own(ex[h], __shfl_sync(0xFFFFFFFFu, sw, 8u * (r + h) + 2u * i + (q >> 2)), q, i);
        }
      }
      float acc[EP][2];
#pragma unroll
      for (uint32_t j = 0; j < EP; j++) acc[j][0] = acc[j][1] = 0.0f;
      for (uint32_t l = 0; l < LR; l++) {
        const uint32_t w0 = n0, w1 = n1;
        const uint32_t next = l + 1u < LR ? r * LR + l + 1u : (r + 2u) * LR;
        if (next < RW * LR) {
          n0 = K06_LDW(cl + next * 32u);
          n1 = K06_LDW(cl + next * 32u + KW);
        }
        uint32_t a[2][4];
#pragma unroll
        for (uint32_t u = 0; u < 2u; u++) {
          a[u][0] = code_pair((w0 >> (16u * u)) & 255u);
          a[u][1] = code_pair((w1 >> (16u * u)) & 255u);
          a[u][2] = code_pair((w0 >> (16u * u + 8u)) & 255u);
          a[u][3] = code_pair((w1 >> (16u * u + 8u)) & 255u);
        }
        float sc[2];
#pragma unroll
        for (uint32_t h = 0; h < 2u; h++) {
          uint32_t e;
          if (STAGE == 1) {
            e = (ex[h] >> (8u * l)) & 255u;
          } else if (base[h] == kFarBase) {
            e = __ldg(rec + p.off_scales + (r_a + r + h) * kG2 + 8u * l + q);
          } else {
            e = base[h] + w2_delta(ex[h], l);
          }
          sc[h] = scale_of(e);
        }
        const uint32_t wr = 32u * l + lane; /* the lane's word of the row */
#pragma unroll
        for (uint32_t j = 0; j < EP; j++) {
          if ((live >> j) & 1u) {
            const uint32_t* const xj = xs + j * 4u * KW + wr;
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t u = 0; u < 2u; u++) {
              const uint32_t b[2] = {xj[2u * u * KW], xj[(2u * u + 1u) * KW]};
              mma_m16n8k16(c, a[u], b);
            }
            acc[j][0] += diag ? __fmul_rn(sc[0], (q & 1u) ? c[1] : c[0]) : 0.0f;
            acc[j][1] += diag ? __fmul_rn(sc[1], (q & 1u) ? c[3] : c[2]) : 0.0f;
          }
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < EP; j++) {
        if ((live >> j) & 1u) {
          const float s0 = sum_of_warp(acc[j][0]), s1 = sum_of_warp(acc[j][1]);
          if (lane == 0) {
            rs[j * OUT + warp * RW + r] = s0;
            rs[j * OUT + warp * RW + r + 1u] = s1;
          }
        }
      }
    }
    uint32_t nx = 0u;
    if (tid == 0) nx = atomicAdd(p.next, 1u); /* on its way during the epilogue */
    __syncthreads();
    if (STAGE == 1) {
      for (uint32_t i = tid; i < EP * OUT; i += 128u) {
        const uint32_t j = i / OUT;
        if ((live >> j) & 1u) p.h[(uint64_t)slots[j] * kMid + it.sub * OUT + i % OUT] = f32_to_f16(clamped_relu2_f32(rs[i], p.clamp) * 0.25f);
      }
    } else if (tid < OUT) {
      p.y[(uint64_t)slots[0] * kLat + it.sub * OUT + tid] = rs[tid] * p.g_weight[it.ent0] * 4.0f;
    }
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
}

/* The exponents of the groups a lane of k_s2_wide walks, of one row. */
struct RowScales {
  uint64_t deltas;
  uint32_t base;
  const uint8_t* far; /* a far row's own bytes, else null */
};
__device__ __forceinline__ float scale_at(const RowScales& r, uint32_t g) {
  return scale_of(r.far ? (uint32_t)__ldg(r.far + g) : r.base + ((uint32_t)(r.deltas >> (2u * g)) & 3u));
}
/* Row `r` of W1 (all 24 groups), or of W2 (its quarter `part`: 32 groups). */
template <int FMT, int STAGE>
__device__ __forceinline__ RowScales row_scales(const uint8_t* plane, const uint8_t* scales, uint32_t r, uint32_t part) {
  RowScales o;
  if (STAGE == 1) {
    const unsigned long long w = __ldg((const unsigned long long*)plane + r);
    const uint32_t lo = (uint32_t)w, hi = (uint32_t)(w >> 32);
    o.base = lo & 255u;
    o.deltas = w1_deltas(lo, hi);
    o.far = (hi & kFar) ? w1_far<kKept<FMT>>(plane, r, lo) : nullptr;
  } else {
    const uint4 a = __ldg((const uint4*)(plane + kDeltas) + 2u * r), b = __ldg((const uint4*)(plane + kDeltas) + 2u * r + 1u);
    const uint32_t d[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    o.base = __ldg(plane + kBases + r);
    o.deltas = w2_deltas(d, part);
    o.far = o.base == kFarBase ? scales + r * kG2 + 32u * part : nullptr;
  }
  return o;
}

/* A stage of an expert over up to 32 of its routes: k_expert<X_MXFP4, STAGE, 4> (see there). A block takes
 * 64 rows of W1, or 16 rows of W2 with a quarter of the columns a warp. Shared, 4-byte words:
 * lut[256] | part[4 · 32 · 4 · 4] | red[32][OUT] | pre[2 · (maxg + 1)]. */
constexpr uint32_t kWide = 4, kWideCap = 8u * kWide; /* batches of eight routes */

template <int FMT, int STAGE>
__global__ void __launch_bounds__(128) k_s2_wide(S2P s) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr uint32_t N = STAGE == 1 ? kMid : kLat, K = STAGE == 1 ? kLat : kMid;
  constexpr uint32_t TILES = STAGE == 1 ? 4u : 1u, KS = STAGE == 1 ? 1u : 4u, OUT = 16u * TILES, SUBS = N / OUT;
  constexpr uint32_t G = K / 32u / KS; /* groups a warp walks */
  const ExpP& p = s.e;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  uint32_t* const lut = smem;
  float* const part = (float*)(smem + 256);
  float* const red = part + 4u * 32u * kWide * 4u;
  uint32_t* const pre = (uint32_t*)(red + kWideCap * OUT);
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);

  if (tid == 0) list_items(p, pre, size, kWideCap, SUBS);
  for (uint32_t i = tid; i < 256u; i += 128u) lut[i] = code_pair(i);
  if (STAGE == 1 && blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * kLat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size], tl = warp / KS, kp = warp % KS;

  for (uint32_t item = blockIdx.x; item < total; item += gridDim.x) {
    const Work it = work_of(p, pre, size, kWideCap, SUBS, item);
    if (it.expert >= p.n_experts) continue;
    const uint8_t* const rec = p.rec + (uint64_t)it.expert * p.stride;
    const uint8_t* const plane = s.plane + (uint64_t)it.expert * s.plane_stride;
    const uint32_t r0 = it.sub * OUT + tl * 16u + r_lo;
    float tot[kWide][4];
    const uint32_t* xb[kWide]; /* the lane's activations: route 8bt + lane / 4, column pairs tq and tq + 4 */
    bool on[kWide];
#pragma unroll
    for (uint32_t bt = 0; bt < kWide; bt++) {
      tot[bt][0] = tot[bt][1] = tot[bt][2] = tot[bt][3] = 0.0f;
      const uint32_t m = bt * 8u + r_lo;
      on[bt] = false;
      xb[bt] = (const uint32_t*)p.x;
      if (m < it.n_ent) {
        const uint32_t t = (uint32_t)p.g_token[it.ent0 + m], sl = (uint32_t)p.g_slot[it.ent0 + m];
        if (t < p.rows && sl < p.top_k) {
          on[bt] = true;
          xb[bt] = (const uint32_t*)(p.x + (STAGE == 1 ? (uint64_t)t : (uint64_t)t * p.top_k + sl) * K) + tq + kp * G * 16u;
        }
      }
    }
    const RowScales lo = row_scales<FMT, STAGE>(plane, rec + p.off_scales, r0, kp), hi = row_scales<FMT, STAGE>(plane, rec + p.off_scales, r0 + 8u, kp);
    const uint32_t* const cl = (const uint32_t*)(rec + p.off_codes) + r0 * (K / 8u) + kp * G * 4u;
    const uint32_t* const ch = cl + K; /* eight rows on */
    for (uint32_t g = 0; g < G; g++) {
      float c[kWide][4];
#pragma unroll
      for (uint32_t bt = 0; bt < kWide; bt++) c[bt][0] = c[bt][1] = c[bt][2] = c[bt][3] = 0.0f;
#pragma unroll
      for (uint32_t cb = 0; cb < 2u; cb++) {
        const uint32_t at = 4u * g + 2u * cb, sh = 8u * tq;
        const uint32_t a[4] = {lut[(__ldg(cl + at) >> sh) & 255u], lut[(__ldg(ch + at) >> sh) & 255u], lut[(__ldg(cl + at + 1u) >> sh) & 255u],
                               lut[(__ldg(ch + at + 1u) >> sh) & 255u]};
#pragma unroll
        for (uint32_t bt = 0; bt < kWide; bt++) {
          const uint32_t b[2] = {on[bt] ? xb[bt][4u * at] : 0u, on[bt] ? xb[bt][4u * at + 4u] : 0u};
          mma_m16n8k16(c[bt], a, b);
        }
      }
      const float s_lo = scale_at(lo, g), s_hi = scale_at(hi, g);
#pragma unroll
      for (uint32_t bt = 0; bt < kWide; bt++) {
        tot[bt][0] += s_lo * c[bt][0];
        tot[bt][1] += s_lo * c[bt][1];
        tot[bt][2] += s_hi * c[bt][2];
        tot[bt][3] += s_hi * c[bt][3];
      }
    }
    float* const mine = part + tid * (kWide * 4u);
#pragma unroll
    for (uint32_t bt = 0; bt < kWide; bt++)
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) mine[bt * 4u + j] = tot[bt][j];
    __syncthreads();
    /* red[route][row]: row r of tile tl for route 8bt + mm is in lane 4(r % 8) + mm / 2, word 2(r / 8) + mm % 2
     * of batch bt, in each of the tile's KS warps. */
    for (uint32_t idx = tid; idx < it.n_ent * OUT; idx += 128u) {
      const uint32_t m = idx / OUT, nl = idx % OUT, r = nl & 15u, bt = m >> 3, mm = m & 7u;
      const float* const src = part + ((nl >> 4) * KS * 32u + 4u * (r & 7u) + (mm >> 1)) * (kWide * 4u) + bt * 4u + 2u * (r >> 3) + (mm & 1u);
      float v = 0.0f;
      for (uint32_t w = 0; w < KS; w++) v += src[w * 32u * (kWide * 4u)];
      red[idx] = v;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < it.n_ent * OUT; idx += 128u) {
      const uint32_t m = idx / OUT, t = (uint32_t)p.g_token[it.ent0 + m], sl = (uint32_t)p.g_slot[it.ent0 + m];
      if (t >= p.rows || sl >= p.top_k) continue;
      const uint64_t at = ((uint64_t)t * p.top_k + sl) * N + it.sub * OUT + idx % OUT;
      if (STAGE == 1) {
        p.h[at] = f32_to_f16(clamped_relu2_f32(red[idx], p.clamp) * 0.25f);
      } else {
        p.y[at] = red[idx] * p.g_weight[it.ent0 + m] * 4.0f;
      }
    }
    __syncthreads();
  }
}

/* ---- packing, at load ----------------------------------------------------------------------- */

struct PackP {
  const uint8_t* s1; /* record 0's scale planes; records are `stride` apart */
  const uint8_t* s2;
  uint64_t stride;
  uint8_t* image; /* S2 planes, kPlane bytes apart, zero before k_s2_pack */
  uint64_t image_stride;
  uint32_t* count; /* [0], [1] far rows of W1, of W2; [2] the most of W1 in a record; [3] exponents k_s2_check found changed */
};

/* A block packs one record. Shared, 4-byte words: far[kMid / 32], a bit a row of W1 | before[kMid / 32], far
 * rows before each word. */
constexpr uint32_t kFarWords = kMid / 32u;

__global__ void __launch_bounds__(256) k_s2_pack(PackP p) {
  extern __shared__ uint32_t smem[];
  uint32_t* const far = smem;
  uint32_t* const before = far + kFarWords;
  const uint32_t tid = threadIdx.x;
  const uint32_t* const s1 = (const uint32_t*)row_at(p.s1, p.stride, blockIdx.x);
  const uint4* const s2 = (const uint4*)row_at(p.s2, p.stride, blockIdx.x);
  uint8_t* const out = row_at(p.image, p.image_stride, blockIdx.x);
  if (tid < kFarWords) far[tid] = 0u;
  __syncthreads();
  for (uint32_t r = tid; r < kMid; r += 256u) {
    uint32_t e[6];
    uint64_t word;
#pragma unroll
    for (uint32_t i = 0; i < 6u; i++) e[i] = s1[6u * r + i];
    if (pack_w1(word, e)) {
      ((unsigned long long*)out)[r] = word;
    } else {
      atomicOr(&far[r / 32u], 1u << (r % 32u));
    }
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < kFarWords; i++) {
      before[i] = n;
      n += (uint32_t)__popc(far[i]);
    }
    atomicAdd(&p.count[0], n);
    atomicMax(&p.count[2], n);
  }
  __syncthreads();
  for (uint32_t r = tid; r < kMid; r += 256u) {
    const uint32_t f = far[r / 32u], bit = 1u << (r % 32u);
    if (!(f & bit)) continue;
    const uint32_t at = before[r / 32u] + (uint32_t)__popc(f & (bit - 1u));
    ((unsigned long long*)out)[r] = (unsigned long long)kFar << 32 | at;
    if (at >= kOverRows) continue; /* the launcher sees count[2] and drops the image */
#pragma unroll
    for (uint32_t i = 0; i < 6u; i++) ((uint32_t*)(out + kOver))[6u * at + i] = s1[6u * r + i];
  }
  uint32_t n = 0;
  for (uint32_t r = tid; r < kLat; r += 256u) {
    uint32_t e[32], d[8], base;
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      const uint4 v = s2[8u * r + i];
      e[4u * i] = v.x, e[4u * i + 1u] = v.y, e[4u * i + 2u] = v.z, e[4u * i + 3u] = v.w;
    }
    const bool ok = pack_w2(base, d, e);
    n += ok ? 0u : 1u;
    out[kBases + r] = (uint8_t)(ok ? base : kFarBase);
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) ((uint32_t*)(out + kDeltas))[8u * r + i] = ok ? d[i] : 0u;
  }
  if (n) atomicAdd(&p.count[1], n);
}

/* Reads every exponent of a record back the way each of the two kernels does, and compares it with the
 * original. */
__global__ void __launch_bounds__(256) k_s2_check(PackP p) {
  const uint32_t tid = threadIdx.x;
  const uint8_t* const s1 = row_at(p.s1, p.stride, blockIdx.x);
  const uint8_t* const s2 = row_at(p.s2, p.stride, blockIdx.x);
  const uint8_t* const plane = row_at((const uint8_t*)p.image, p.image_stride, blockIdx.x);
  uint32_t bad = 0;
  for (uint32_t r = tid; r < kMid; r += 256u) {
    const uint32_t lo = ((const uint32_t*)plane)[2u * r], hi = ((const uint32_t*)plane)[2u * r + 1u];
    for (uint32_t g = 0; g < kG1; g++) {
      const uint32_t want = s1[r * kG1 + g];
      if (hi & kFar) {
        bad += lo >= kOverRows || plane[kOver + lo * kG1 + g] != want;
      } else {
        bad += ((w1_three(lo, hi, g % 8u) >> (8u * (g / 8u))) & 255u) != want;
        bad += (lo & 255u) + ((uint32_t)(w1_deltas(lo, hi) >> (2u * g)) & 3u) != want;
      }
    }
  }
  for (uint32_t r = tid; r < kLat; r += 256u) {
    const uint32_t base = plane[kBases + r];
    if (base == kFarBase) continue;
    uint32_t d[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) d[i] = ((const uint32_t*)(plane + kDeltas))[8u * r + i];
    for (uint32_t q = 0; q < 8u; q++) {
      uint32_t own = 0u;
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++) own = w2_own(own, d[2u * i + (q >> 2)], q, i);
      for (uint32_t l = 0; l < 16u; l++) bad += base + w2_delta(own, l) != s2[r * kG2 + 8u * l + q];
    }
    for (uint32_t part = 0; part < 4u; part++) {
      const uint64_t dq = w2_deltas(d, part);
      for (uint32_t g = 0; g < 32u; g++) bad += base + ((uint32_t)(dq >> (2u * g)) & 3u) != s2[r * kG2 + 32u * part + g];
    }
  }
  if (bad) atomicAdd(&p.count[3], bad);
}

/* ---- launchers ------------------------------------------------------------------------------- */

bool has_shape(const SpkWeight& w) { return w.n == kMid && w.k == kLat; }

template <int FMT, int STAGE, uint32_t EP>
SpkStatus launch_s2_line(SpkRt* rt, const S2P& s) {
  constexpr uint32_t K = STAGE == 1 ? kLat : kMid, OUT = STAGE == 1 ? 64u : 16u, N = STAGE == 1 ? kMid : kLat;
  const ExpP& p = s.e;
  const uint64_t worst = (uint64_t)p.rows * p.top_k * (N / OUT);
  const uint32_t smem = 4u * (EP * (K / 2u + 2u * OUT) + EP + 1u + 2u * (p.maxg + 1u));
  /* The grid of launch_line_ep (k06_experts.cu). */
  int per_sm = 0;
  SPK_CUDA(rt, cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_s2_line<FMT, STAGE, EP>, 128, smem));
  const uint32_t cap = (uint32_t)rt->sm_count * (uint32_t)(per_sm > 0 ? per_sm : 1);
  const uint32_t blocks = (uint32_t)(worst < cap ? worst : cap);
  if (p.rows > 1u) {
    spk_launch_alone(rt, k_s2_line<FMT, STAGE, EP>, blocks, 128, smem, s);
  } else {
    spk_launch(rt, k_s2_line<FMT, STAGE, EP>, blocks, 128, smem, s);
  }
  return spk_launched(rt, STAGE == 1 ? "expert W1 S2 lines" : "expert W2 S2 lines");
}

template <int FMT, int STAGE>
SpkStatus launch_s2_wide(SpkRt* rt, const S2P& s) {
  constexpr uint32_t OUT = STAGE == 1 ? 64u : 16u, N = STAGE == 1 ? kMid : kLat;
  const ExpP& p = s.e;
  /* The grid of launch_stage (k06_experts.cu). */
  const uint64_t worst = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / kWideCap) * (N / OUT);
  const uint32_t cap = (uint32_t)rt->sm_count * 8u;
  const uint32_t smem = 4u * (256u + 4u * 32u * kWide * 4u + kWideCap * OUT + 2u * (p.maxg + 1u));
  spk_launch_alone(rt, k_s2_wide<FMT, STAGE>, (uint32_t)(worst < cap ? worst : cap), 128, smem, s);
  return spk_launched(rt, STAGE == 1 ? "expert W1 S2" : "expert W2 S2");
}

/* K08 up to the reduction, for the experts of `FMT`. */
template <int FMT>
SpkStatus launch_s2(SpkRt* rt, const SpkExpertArgs* a, uint32_t line_rows) {
  S2P s1, s2;
  SPK_TRY(expert_stages<FMT>(rt, a, "K08 S2", s1.e, s2.e));
  const SpkWeight& w = a->experts;
  SPK_REQUIRE(rt, has_shape(w), "K08 S2: experts [%u, %u] have no S2 planes", w.n, w.k);
  SPK_REQUIRE(rt, a->chunk_rows == 0 || a->chunk_rows >= a->rows, "K08 S2: h has room for %u of %u rows", a->chunk_rows, a->rows);
  const uint8_t* const plane = FMT == X_MXFP4_S2 ? s1.e.rec + w.aux : (const uint8_t*)(uintptr_t)w.aux;
  s1.plane = s2.plane = plane;
  s1.plane_stride = s2.plane_stride = FMT == X_MXFP4_S2 || plane == s1.e.rec + s1.e.off_scales ? s1.e.stride : kPlane;
  if (((uintptr_t)w.dev | (uintptr_t)plane) & 127u) return spk_fail(rt, SPK_E_UNSUPPORTED, "K08 S2: experts or S2 planes are not line-aligned");
  if (a->rows > line_rows || (a->flags & SPK_EXPERT_PREFILL)) {
    SPK_TRY((launch_s2_wide<FMT, 1>(rt, s1)));
    return launch_s2_wide<X_MXFP4, 2>(rt, s2);
  }
  SpkStatus s = a->rows > 1u ? launch_s2_line<FMT, 1, 3u>(rt, s1) : launch_s2_line<FMT, 1, 1u>(rt, s1);
  if (s == SPK_OK) s = launch_s2_line<X_MXFP4, 2, 1u>(rt, s2);
  if (s != SPK_OK && !rt->capturing) (void)cudaMemsetAsync(s1.e.next, 0, 2u * SPK_EXPERT_NEXT_BYTES, spk_stream(rt)); /* W1's queue is W2's to set back */
  return s;
}

}  // namespace

bool spk_s2_takes(const SpkExpertArgs* a) {
  const SpkWeight& w = a->experts;
  if (w.format != SPK_FMT_MXFP4_S2) return w.aux > 2u; /* planes made at load: they are where `aux` says, or the call is wrong. 1 and 2 are W2 by column (k08_columns.cu) */
  return has_shape(w) && (((uintptr_t)w.dev | w.stride_bytes | w.aux) & 127u) == 0;
}

SpkStatus spk_s2_experts(SpkRt* rt, const SpkExpertArgs* a, uint32_t line_rows) {
  SPK_TRY(a->experts.format == SPK_FMT_MXFP4_S2 ? launch_s2<X_MXFP4_S2>(rt, a, line_rows) : launch_s2<X_MXFP4>(rt, a, line_rows));
  return spk_expert_reduce_launch(rt, a, kLat);
}

extern "C" SpkStatus spk_rt_s2_pack(SpkRt* rt, const SpkWeight* w, void* image, uint32_t install, SpkS2Stats* out) {
  if (!rt || !w || !image || !out) return spk_fail(rt, SPK_E_INVALID, "spk_rt_s2_pack: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "packing scales during a graph capture");
  const uint64_t codes = (uint64_t)kMid * kLat / 2u, record = 2u * (codes + kPlane);
  SPK_REQUIRE(rt, w->format == SPK_FMT_MXFP4 && has_shape(*w) && w->dev && w->stride_bytes == record && w->bytes > 0 && w->bytes % record == 0,
              "spk_rt_s2_pack: not MXFP4 experts [%u, %u]", kMid, kLat);
  SPK_REQUIRE(rt, (((uintptr_t)w->dev | (uintptr_t)image) & 127u) == 0, "spk_rt_s2_pack: experts and image must be line-aligned");
  const uint32_t n = (uint32_t)(w->bytes / record);
  PackP p;
  p.s1 = (const uint8_t*)w->dev + codes;
  p.s2 = p.s1 + kPlane + codes;
  p.stride = record;
  p.image = (uint8_t*)image;
  p.image_stride = kPlane;
  p.count = (uint32_t*)rt->probe_out;
  SPK_CUDA(rt, cudaMemsetAsync(p.count, 0, 16, rt->stream));
  SPK_CUDA(rt, cudaMemsetAsync(p.image, 0, (size_t)n * kPlane, rt->stream));
  spk_launch_alone(rt, k_s2_pack, n, 256, 8u * kFarWords, p);
  SPK_TRY(spk_launched(rt, "S2 pack"));
  spk_launch_alone(rt, k_s2_check, n, 256, 0, p);
  SPK_TRY(spk_launched(rt, "S2 check"));
  SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
  uint32_t count[4];
  SPK_CUDA(rt, cudaMemcpy(count, p.count, sizeof count, cudaMemcpyDeviceToHost));
  *out = {n, count[0], count[1], count[2], count[3], 0u};
  if (count[2] > kOverRows || count[3] != 0u) return SPK_OK; /* the caller reads out->usable */
  out->usable = 1u;
  if (install) {
    SPK_CUDA(rt, cudaMemcpy2DAsync((uint8_t*)w->dev + codes, record, image, kPlane, kPlane, n, cudaMemcpyDeviceToDevice, rt->stream));
    SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
  }
  return SPK_OK;
}

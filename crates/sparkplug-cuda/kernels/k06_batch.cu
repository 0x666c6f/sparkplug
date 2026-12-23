/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): decode of W25 experts.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k06_batch.cu — K06 over the rows of a step program (ADR-003): the weights of an expert are
 * streamed once for up to eight of the routes that chose it.
 *
 * Every route comes out bit for bit as `k_expert_line` (k06_experts.cu) computes it, which is what
 * makes a slot's tokens independent of the company it decodes in. That kernel gives a route the
 * diagonal of its MMAs and reads W2 once a route: with 16 rows about two routes share an expert,
 * and half of what it reads of W2 it has read before. Here an MMA takes 16 output rows of a scale
 * group (A) against the same columns of eight routes (B), and all of it is used. What a route's
 * value is made of stays the same:
 *
 *   - the columns that share an MMA, their K positions, and the chain of a group's MMAs from zero;
 *   - `scale · group` rounded on its own, then added (never fused);
 *   - eight sums a row, by the group's index modulo 8, each from +0 in increasing order, and the
 *     tree that closes them, ((s0+s1)+(s4+s5)) + ((s2+s3)+(s6+s7)): the lanes of a code line and
 *     the reduction over a warp there, registers of one lane here;
 *   - the epilogues, W1's rotation as 64 additions in order.
 *
 * That an element of an MMA does not depend on the place of its row or column is not something the
 * PTX documentation promises (it leaves the order of accumulation open). tests/experts.rs compares
 * the two kernels bit for bit.
 *
 * The codes. A code line is eight scale groups of one row; four lanes, a quad, hold a group. An MMA
 * wants a group of eight (sixteen) rows, one in every quad: `quad_transpose` turns eight lines of
 * the same groups into eight registers of that kind with twelve shuffles, and no load ever takes
 * less than a line.
 *
 * The geometry is NemoChonk-Nano's, W1 [4096, 768] and W2 [768, 4096]; any other, and MXFP4 (K08,
 * the drafter: at eight rows this way gained it 1 to 2 %), takes `k_expert_line` or the template of
 * k06_experts.cu. */
#include "k06_experts.cuh"

namespace {

constexpr uint32_t kRoutes = 8;               /* routes of one expert an item takes: the columns of an MMA */
constexpr uint32_t kMid = 4096, kLat = 768;
constexpr uint32_t kWordPairs = 8;            /* FP16 column pairs of a code word … */
constexpr uint32_t kGroupPairs = 4u * kWordPairs, kLinePairs = 8u * kGroupPairs; /* … of a scale group, of a code line */
constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
/* The least rows of a call the batch kernel takes. The window of a single stream (three rows at
 * K = 2) stays with the line kernel, which costs it no more alone; from here on routes share
 * experts often enough. */
constexpr uint32_t kBatchRows = 5;

/* Where route m's activations start in a buffer of `w` words a route (a multiple of 32). The 32
 * lanes of a warp read the word `route_at(lane / 4, w) + 8 · (lane % 4) + c` at once: 32 banks. */
__device__ __forceinline__ constexpr uint32_t route_at(uint32_t m, uint32_t w) { return m * w + m; }

/* w[i] = word (line i, quad lane / 4) becomes w[g] = word (line lane / 4, quad g); the place of a
 * lane in its quad stays. */
__device__ __forceinline__ void quad_transpose(uint32_t* w, uint32_t lane) {
#pragma unroll
  for (uint32_t b = 4u; b > 0u; b >>= 1) {
    const bool up = (lane & (4u * b)) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      if (i & b) continue;
      const uint32_t r = __shfl_xor_sync(0xFFFFFFFFu, up ? w[i] : w[i + b], 4u * b);
      if (up) {
        w[i] = r;
      } else {
        w[i + b] = r;
      }
    }
  }
}

/* One scale group of two output rows a lane (w0, w1: their words) against eight routes, added to
 * the group's sums `acc` with the rows' scales. `x`: the lane's column pairs of the group. */
__device__ __forceinline__ void batch_group(float acc[4], uint32_t w0, uint32_t w1, const uint32_t* x, float s0, float s1) {
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t u = 0; u < 4u; u++) {
    uint32_t a[4];
    w25_fragment(a, w0, w1, u);
    const uint32_t b[2] = {x[u], x[4u + u]};
    mma_m16n8k16(c, a, b);
  }
  acc[0] += __fmul_rn(s0, c[0]);
  acc[1] += __fmul_rn(s0, c[1]);
  acc[2] += __fmul_rn(s1, c[2]);
  acc[3] += __fmul_rn(s1, c[3]);
}

__device__ __forceinline__ void close_sums(float v[4], const float acc[8][4]) {
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) v[i] = ((acc[0][i] + acc[1][i]) + (acc[4][i] + acc[5][i])) + ((acc[2][i] + acc[3][i]) + (acc[6][i] + acc[7][i]));
}

/* The items of a stage: every eight routes of a group are `subs` items. pre[2g], pre[2g + 1]: the
 * items and routes before group g. */
__device__ __forceinline__ void count_items(const ExpP& p, uint32_t* pre, uint32_t size, uint32_t subs) {
  uint32_t items = 0, entries = 0;
  for (uint32_t gi = 0; gi < size; gi++) {
    pre[2u * gi] = items;
    pre[2u * gi + 1u] = entries;
    const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
    items += (c + kRoutes - 1u) / kRoutes * subs;
    entries += c;
  }
  pre[2u * size] = items;
  pre[2u * size + 1u] = entries;
}

struct Item {
  uint32_t expert, sub, ent0, n_ent;
};

__device__ __forceinline__ Item item_of(const ExpP& p, const uint32_t* pre, uint32_t size, uint32_t subs, uint32_t item) {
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
  Item it;
  it.sub = local % subs;
  it.ent0 = pre[2u * gi + 1u] + local / subs * kRoutes;
  it.n_ent = min(kRoutes, pre[2u * gi + 3u] - it.ent0);
  it.expert = (uint32_t)p.g_expert[gi];
  return it;
}

/* The (row, slot) index of route j of an item, kNoSlot without one. */
__device__ __forceinline__ uint32_t slot_of(const ExpP& p, const Item& it, uint32_t j) {
  if (j >= it.n_ent || it.expert >= p.n_experts) return kNoSlot;
  const uint32_t t = (uint32_t)p.g_token[it.ent0 + j], s = (uint32_t)p.g_slot[it.ent0 + j];
  return t < p.rows && s < p.top_k ? t * p.top_k + s : kNoSlot;
}

/* W1: an item is a 64-row block, 16 rows a warp. A row is one and a half code lines, twelve scales.
 * Shared, 4-byte words: xs[route_at(8)] | scales[4][96] | red[8][64] | slot[8] | src[8] | take |
 * pre[2 · (maxg + 1)]. */
constexpr uint32_t kW1Subs = kMid / 64u, kW1Pairs = kLat / 2u, kW1Row = kLat / 16u; /* items an expert; column pairs, code words of a row */
constexpr uint32_t kW1Xs = kRoutes * (kW1Pairs + 1u), kW1Scales = 96u;
constexpr uint32_t kW1Words = kW1Xs + 4u * kW1Scales + kRoutes * 64u + 2u * kRoutes + 1u;

__global__ void __launch_bounds__(128) k_expert_batch_w1(ExpP p) {
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  uint32_t* const xs = smem;
  uint32_t* const mine = xs + kW1Xs + warp * kW1Scales;
  float* const red = (float*)(xs + kW1Xs + 4u * kW1Scales);
  uint32_t* const slots = (uint32_t*)(red + kRoutes * 64u);
  uint32_t* const src = slots + kRoutes;
  uint32_t* const take = src + kRoutes;
  uint32_t* const pre = take + 1;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  if (tid == 0) {
    count_items(p, pre, size, kW1Subs);
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = atomicAdd(p.next, 1u);
  }
  if (blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint32_t* const xl = xs + route_at(q, kW1Pairs) + kWordPairs * tq;
  /* The lane's two output rows of a tile, and their scales. */
  const uint32_t row0 = 2u * q, row1 = 2u * q + 1u;
  const uint16_t* const sc0 = (const uint16_t*)(mine + row0 * (kW1Scales / 16u));
  const uint16_t* const sc1 = (const uint16_t*)(mine + row1 * (kW1Scales / 16u));

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    const Item it = item_of(p, pre, size, kW1Subs, item);
    if (tid < kRoutes) {
      const uint32_t s = slot_of(p, it, tid);
      slots[tid] = s;
      src[tid] = s == kNoSlot ? kNoSlot : (uint32_t)p.g_token[it.ent0 + tid];
    }
    const uint32_t e = it.expert < p.n_experts ? it.expert : 0u;
    const uint8_t* const rec = p.rec + (uint64_t)e * p.stride;
    const uint32_t r_a = it.sub * 64u + warp * 16u;
    const uint32_t* const cl = (const uint32_t*)(rec + p.off_codes) + (uint64_t)r_a * kW1Row + lane;
    const uint32_t* const sl = (const uint32_t*)(rec + p.off_scales) + r_a * (kW1Scales / 16u) + lane;
    /* The warp's scale and code lines are on their way while the block stages the activations. Three
     * code lines hold two rows: groups 0–7 of the first; its 8–11 and 0–3 of the second; 4–11 of the
     * second. */
    uint32_t sw[3], ta[8], tb[8], tc[8];
#pragma unroll
    for (uint32_t d = 0; d < 3u; d++) sw[d] = K06_LDW(sl + d * 32u);
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      ta[i] = K06_LDW(cl + 3u * i * 32u);
      tb[i] = K06_LDW(cl + (3u * i + 1u) * 32u);
      tc[i] = K06_LDW(cl + (3u * i + 2u) * 32u);
    }
    __syncthreads();
#pragma unroll 8
    for (uint32_t i = tid; i < kRoutes * kW1Pairs; i += 128u) {
      const uint32_t m = i / kW1Pairs, v = i % kW1Pairs, t = src[m];
      if (t != kNoSlot) xs[route_at(m, kW1Pairs) + v] = ((const uint32_t*)p.x)[(uint64_t)t * kW1Pairs + v];
    }
#pragma unroll
    for (uint32_t d = 0; d < 3u; d++) mine[d * 32u + lane] = sw[d];
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (uint32_t s = 0; s < 8u; s++) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;
    quad_transpose(ta, lane);
    quad_transpose(tb, lane);
    quad_transpose(tc, lane);
#pragma unroll
    for (uint32_t g = 0; g < 12u; g++) {
      const uint32_t w0 = g < 8u ? ta[g & 7u] : tb[g & 7u], w1 = g < 4u ? tb[4u + (g & 3u)] : tc[(g + 4u) & 7u];
      batch_group(acc[g & 7u], w0, w1, xl + g * kGroupPairs, f16_to_f32(sc0[g]), f16_to_f32(sc1[g]));
    }
    float v[4];
    close_sums(v, acc);
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) red[(2u * tq + (j & 1u)) * 64u + warp * 16u + (j < 2u ? row0 : row1)] = clamped_relu2_f32(v[j], p.clamp) * 0.25f;
    uint32_t nx = 0u;
    if (tid == 0) nx = atomicAdd(p.next, 1u); /* on its way during the epilogue */
    __syncthreads();
    for (uint32_t i = tid; i < kRoutes * 64u; i += 128u) {
      const uint32_t j = i / 64u, o = i % 64u, slot = slots[j];
      if (slot == kNoSlot) continue;
      /* numerics::wht64_rotate: H(sign ⊙ v) / 8 over the block's 64 rows; bit r of (hi, lo) is the
       * sign of term r. */
      const uint32_t* const rj = (const uint32_t*)red + j * 64u;
      uint32_t lo = (uint32_t)p.wht_mask, hi = (uint32_t)(p.wht_mask >> 32);
      const uint32_t walsh = (o & 1u ? 0xAAAAAAAAu : 0u) ^ (o & 2u ? 0xCCCCCCCCu : 0u) ^ (o & 4u ? 0xF0F0F0F0u : 0u) ^ (o & 8u ? 0xFF00FF00u : 0u) ^ (o & 16u ? 0xFFFF0000u : 0u);
      lo ^= walsh;
      hi ^= o & 32u ? ~walsh : walsh;
      float sum = 0.0f;
#pragma unroll 16
      for (uint32_t r = 0; r < 64u; r++) sum += __uint_as_float(rj[r] ^ (((r < 32u ? lo : hi) << (31u - (r & 31u))) & 0x80000000u));
      p.h[(uint64_t)slot * kMid + it.sub * 64u + o] = f32_to_f16(sum * 0.125f);
    }
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
}

/* W2: an item is eight tiles of 16 rows, one a warp. A route's activations are 8 KB, more than a
 * block has room for eight times: they pass through two windows of a code line's columns, one read
 * while the other is filled. A row is eight code lines, a line of scales. Shared, 4-byte words:
 * xs[2][route_at(8)] | scales[8][16][33] | slot[8] | take | pre[2 · (maxg + 1)]. */
constexpr uint32_t kW2Warps = 8, kW2Threads = kW2Warps * 32u, kW2Subs = kLat / (16u * kW2Warps);
constexpr uint32_t kW2Lines = kMid / 2u / kLinePairs, kW2Row = kW2Lines * 32u; /* code lines (windows), code words of a row */
constexpr uint32_t kW2Xs = kRoutes * (kLinePairs + 1u);
constexpr uint32_t kW2ScaleRow = 33; /* words between the scales of two rows: a line and one, so that eight rows are in eight banks */
constexpr uint32_t kW2Words = 2u * kW2Xs + kW2Warps * 16u * kW2ScaleRow + kRoutes + 1u;

__global__ void __launch_bounds__(kW2Threads) k_expert_batch_w2(ExpP p) {
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr uint32_t ST = kRoutes * kLinePairs / kW2Threads; /* words of a window a thread stages */
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  uint32_t* const xs = smem;
  uint32_t* const mine = xs + 2u * kW2Xs + warp * 16u * kW2ScaleRow;
  uint32_t* const slots = xs + 2u * kW2Xs + kW2Warps * 16u * kW2ScaleRow;
  uint32_t* const take = slots + kRoutes;
  uint32_t* const pre = take + 1;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  if (tid == 0) {
    count_items(p, pre, size, kW2Subs);
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = atomicAdd(p.next, 1u);
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint32_t xat = route_at(q, kLinePairs) + kWordPairs * tq;
  const uint16_t* const sc0 = (const uint16_t*)(mine + q * kW2ScaleRow);
  const uint16_t* const sc1 = (const uint16_t*)(mine + (q + 8u) * kW2ScaleRow);
  /* Window l of the routes' activations, into its buffer. */
  auto stage = [&](uint32_t l) {
    uint32_t v[ST];
#pragma unroll
    for (uint32_t i = 0; i < ST; i++) {
      const uint32_t at = tid + i * kW2Threads, slot = slots[at / kLinePairs];
      v[i] = slot == kNoSlot ? 0u : ((const uint32_t*)p.x)[(uint64_t)slot * (kMid / 2u) + l * kLinePairs + at % kLinePairs];
    }
#pragma unroll
    for (uint32_t i = 0; i < ST; i++) {
      const uint32_t at = tid + i * kW2Threads;
      xs[(l & 1u) * kW2Xs + route_at(at / kLinePairs, kLinePairs) + at % kLinePairs] = v[i];
    }
  };

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    const Item it = item_of(p, pre, size, kW2Subs, item);
    if (tid < kRoutes) slots[tid] = slot_of(p, it, tid);
    const uint32_t e = it.expert < p.n_experts ? it.expert : 0u;
    const uint8_t* const rec = p.rec + (uint64_t)e * p.stride;
    const uint32_t r_a = (it.sub * kW2Warps + warp) * 16u;
    const uint32_t* const cl = (const uint32_t*)(rec + p.off_codes) + r_a * kW2Row + lane;
    const uint32_t* const sl = (const uint32_t*)(rec + p.off_scales) + r_a * 32u + lane;
    uint32_t w[16], sw[16];
#pragma unroll
    for (uint32_t i = 0; i < 16u; i++) w[i] = K06_LDW(cl + i * kW2Row);
#pragma unroll
    for (uint32_t i = 0; i < 16u; i++) sw[i] = K06_LDW(sl + i * 32u);
    uint32_t nx = 0u;
    if (tid == 0) nx = atomicAdd(p.next, 1u);
    __syncthreads();
    stage(0u);
#pragma unroll
    for (uint32_t i = 0; i < 16u; i++) mine[i * kW2ScaleRow + lane] = sw[i];
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (uint32_t s = 0; s < 8u; s++) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;
    for (uint32_t l = 0; l < kW2Lines; l++) {
      quad_transpose(w, lane);
      quad_transpose(w + 8u, lane);
      const uint32_t* const xl = xs + (l & 1u) * kW2Xs + xat;
      const bool more = l + 1u < kW2Lines;
      uint32_t nw[16];
      /* As a group's two words are used up, two lines of the next window are asked for. */
#pragma unroll
      for (uint32_t g = 0; g < 8u; g++) {
        batch_group(acc[g], w[g], w[8u + g], xl + g * kGroupPairs, f16_to_f32(sc0[8u * l + g]), f16_to_f32(sc1[8u * l + g]));
        nw[g] = nw[8u + g] = 0u;
        if (more) {
          nw[g] = K06_LDW(cl + g * kW2Row + (l + 1u) * 32u);
          nw[8u + g] = K06_LDW(cl + (8u + g) * kW2Row + (l + 1u) * 32u);
        }
      }
      if (more) {
        stage(l + 1u);
        __syncthreads();
      }
#pragma unroll
      for (uint32_t i = 0; i < 16u; i++) w[i] = nw[i];
    }
    float v[4];
    close_sums(v, acc);
#pragma unroll
    for (uint32_t r = 0; r < 2u; r++) {
      const uint32_t j = 2u * tq + r, slot = slots[j];
      if (slot == kNoSlot) continue;
      const float wg = p.g_weight[it.ent0 + j];
      float* const y = p.y + (uint64_t)slot * kLat + r_a;
      y[q] = v[r] * wg * 4.0f;
      y[q + 8u] = v[2u + r] * wg * 4.0f;
    }
    __syncthreads();
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
}

/* A grid of `per_sm` blocks an SM, and no more than there can be items. */
SpkStatus launch_batch(SpkRt* rt, void (*kernel)(ExpP), const ExpP& p, uint32_t per_sm, uint32_t subs, uint32_t threads, uint32_t words, const char* what) {
  const uint64_t items = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / kRoutes) * subs, blocks = (uint64_t)rt->sm_count * per_sm;
  spk_launch_alone(rt, kernel, (uint32_t)(items < blocks ? items : blocks), threads, 4u * (words + 2u * (p.maxg + 1u)), p);
  return spk_launched(rt, what);
}

}  // namespace

bool spk_expert_batch_takes(const SpkExpertArgs* a) {
  return a->experts.format == SPK_FMT_W25Q2 && a->experts.n == kMid && a->experts.k == kLat && a->rows >= kBatchRows;
}

/* The blocks of an SM leave registers and shared memory for the mixer's kernels, which run on the
 * other lane at the same time (M2_NOTES.md §13): W1's five and W2's two that would fit are no
 * faster alone, and a step takes 3 % longer with them. */
SpkStatus spk_expert_batch(SpkRt* rt, const SpkExpertArgs* a) {
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_W25>(rt, a, "K06 batch", p1, p2));
  SPK_TRY(launch_batch(rt, k_expert_batch_w1, p1, 4u, kW1Subs, 128u, kW1Words, "expert W1 batch"));
  return launch_batch(rt, k_expert_batch_w2, p2, 1u, kW2Subs, kW2Threads, kW2Words, "expert W2 batch");
}

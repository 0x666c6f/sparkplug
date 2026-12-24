/* SPDX-License-Identifier: Apache-2.0 */

/* k08_batch.cu — W1 of K08 over the rows of a step (ADR-003): the weights of an MXFP4 expert of [4096, 768] are
 * streamed once for up to eight of the routes that chose it, as k06_batch.cu does it for W25.
 *
 * Every route has the bits `k_expert_line<X_MXFP4, 1, ·, 1>` (k06_experts.cu) gives it, whoever shares its expert, so
 * which of the two kernels takes a step is a question of speed alone. What a route's value is made of stays the same:
 *
 *   - a scale group (32 columns, four code words) is two MMAs chained from zero. The first takes bytes 0 and 1 of each
 *     word, the second bytes 2 and 3, a word's codes at the K positions they have there;
 *   - `scale · group` rounded on its own, then added (never fused);
 *   - eight sums a row, by the group's index modulo 8, each from +0 in increasing order, and the tree that closes them,
 *     ((s0+s1)+(s4+s5)) + ((s2+s3)+(s6+s7));
 *   - the epilogue, `clamped_relu2 · 0.25`.
 *
 * As in k06_batch.cu this needs an element of an MMA not to depend on the place of its row and column.
 * tests/experts.rs holds the device to it.
 *
 * A row is three code lines of eight groups. Four lanes, a quad, hold a group of a line they have loaded;
 * `quad_transpose` turns eight such lines, a row each, into eight registers a lane, one a group, whose rows are in the
 * quads: the A fragments. So no load takes less than a line, and none is made twice. */
#include "k06_experts.cuh"

namespace {

constexpr uint32_t kRoutes = 8;                            /* routes of one expert an item takes: the columns of an MMA */
constexpr uint32_t kMid = 4096, kLat = 768;
constexpr uint32_t kPairs = kLat / 2u;                     /* FP16 column pairs of a row */
constexpr uint32_t kRowWords = kLat / 8u, kRowLines = 3u;  /* code words and code lines of a row */
constexpr uint32_t kOut = 64u, kSubs = kMid / kOut;        /* rows of an item, 16 a warp; items an expert */
constexpr uint32_t kScaleWords = 96u;                      /* the scales of a warp's rows, 24 bytes each: three lines */
constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
constexpr uint32_t kBatchRows = 2; /* the least rows of a call it takes: over one row the line kernel is as fast */
constexpr uint32_t kBlocks = 4;    /* an SM; five of them gained nothing */

/* Where route m's activations start. The lanes of a warp read 16 bytes each at `route_at(lane / 4) + 4 · (lane % 4) + c`:
 * eight neighbours are in 32 banks. */
__device__ __forceinline__ constexpr uint32_t route_at(uint32_t m) { return m * (kPairs + 16u); }
constexpr uint32_t kXs = kRoutes * (kPairs + 16u);
constexpr uint32_t kWords = kXs + 4u * kScaleWords + 2u * kRoutes + 2u;

/* w[i] = word (line i, quad lane / 4) becomes w[g] = word (line lane / 4, quad g); the place of a lane in its quad
 * stays. As in k06_batch.cu. */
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

/* Two E2M1 codes, the low and the high nibble of a byte, as an FP16 pair: exact. */
__device__ __forceinline__ uint32_t code_pair(uint32_t b) {
  const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 7u) << 4) | ((b & 0x70u) << 8));
  return mag | ((b & 8u) << 12) | ((b & 0x80u) << 24);
}
/* numerics::e8m0_to_f32: 2^(e − 127); e = 0 is the subnormal 2^-127, e = 255 NaN. */
__device__ __forceinline__ float scale_of(uint32_t e) { return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? e << 23 : 0x00400000u); }

struct Item {
  uint32_t expert, sub, ent0, n_ent;
};

__device__ __forceinline__ Item item_of(const ExpP& p, const uint32_t* pre, uint32_t size, uint32_t item) {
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
  it.sub = local % kSubs;
  it.ent0 = pre[2u * gi + 1u] + local / kSubs * kRoutes;
  it.n_ent = min(kRoutes, pre[2u * gi + 3u] - it.ent0);
  it.expert = (uint32_t)p.g_expert[gi];
  return it;
}

/* An item is 64 rows of W1, 16 a warp. Shared, 4-byte words: xs[route_at(8)] | scales[4][96] | slot[8] | src[8] |
 * take[2] | pre[2 · (maxg + 1)]. */
__global__ void __launch_bounds__(128) k_expert_batch_mxfp4(ExpP p) {
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  uint32_t* const xs = smem;
  uint32_t* const mine = xs + kXs + warp * kScaleWords;
  uint32_t* const slots = xs + kXs + 4u * kScaleWords; /* a route's row of h … */
  uint32_t* const src = slots + kRoutes;               /* … and of the activations */
  uint32_t* const take = src + kRoutes;
  uint32_t* const pre = take + 2; /* pre[2g], pre[2g + 1]: the items and routes before group g */
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  if (tid == 0) {
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += (c + kRoutes - 1u) / kRoutes * kSubs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = atomicAdd(p.next, 1u);
  }
  if (blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint4* const xl = (const uint4*)(xs + route_at(q)) + tq;
  /* The scales of the lane's two rows of a tile, eight groups of a code line at a time. */
  const unsigned long long* const sc = (const unsigned long long*)mine + q * kRowLines;

  for (uint32_t item = take[0]; item < total;) {
    const Item it = item_of(p, pre, size, item);
    if (tid < kRoutes) {
      const bool has = tid < it.n_ent && it.expert < p.n_experts;
      const uint32_t t = has ? (uint32_t)p.g_token[it.ent0 + tid] : 0u, s = has ? (uint32_t)p.g_slot[it.ent0 + tid] : 0u;
      const bool on = has && t < p.rows && s < p.top_k;
      slots[tid] = on ? t * p.top_k + s : kNoSlot;
      src[tid] = on ? t : kNoSlot;
    }
    if (tid == 0) take[1] = atomicAdd(p.next, 1u); /* the item after this one */
    const uint8_t* const rec = p.rec + (uint64_t)(it.expert < p.n_experts ? it.expert : 0u) * p.stride;
    const uint32_t r_a = it.sub * kOut + warp * 16u;
    const uint32_t* const cl = (const uint32_t*)(rec + p.off_codes) + (uint64_t)r_a * kRowWords + lane;
    const uint32_t* const sl = (const uint32_t*)(rec + p.off_scales) + r_a * (kScaleWords / 16u) + lane;
    /* The first code line of the warp's 16 rows and all their scales are on their way while the block stages the
     * activations, and each later line of the rows while the one before it is used up. */
    uint32_t w[16], sw[3];
#pragma unroll
    for (uint32_t i = 0; i < 16u; i++) w[i] = K06_LDW(cl + i * kRowWords);
#pragma unroll
    for (uint32_t d = 0; d < 3u; d++) sw[d] = K06_LDW(sl + d * 32u);
    __syncthreads();
    const uint32_t nx = take[1];
    for (uint32_t i = tid; i < it.n_ent * kPairs; i += 128u) {
      const uint32_t m = i / kPairs, v = i % kPairs, t = src[m];
      if (t != kNoSlot) xs[route_at(m) + v] = ((const uint32_t*)p.x)[(uint64_t)t * kPairs + v];
    }
#pragma unroll
    for (uint32_t d = 0; d < 3u; d++) mine[d * 32u + lane] = sw[d];
    __syncthreads();

    float acc[8][4]; /* rows q and q + 8 of the tile, by routes 2tq and 2tq + 1 */
#pragma unroll
    for (uint32_t s = 0; s < 8u; s++) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;
    for (uint32_t l = 0; l < kRowLines; l++) {
      uint32_t nw[16];
#pragma unroll
      for (uint32_t i = 0; i < 16u; i++) nw[i] = l + 1u < kRowLines ? K06_LDW(cl + i * kRowWords + (l + 1u) * 32u) : 0u;
      quad_transpose(w, lane);
      quad_transpose(w + 8u, lane);
      const unsigned long long e0 = sc[l], e1 = sc[8u * kRowLines + l];
#pragma unroll
      for (uint32_t g = 0; g < 8u; g++) {
        const uint4 x = xl[4u * (8u * l + g)];
        const uint32_t w0 = w[g], w1 = w[8u + g];
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t a0[4] = {code_pair(w0 & 255u), code_pair(w1 & 255u), code_pair((w0 >> 8) & 255u), code_pair((w1 >> 8) & 255u)};
        const uint32_t b0[2] = {x.x, x.y};
        mma_m16n8k16(c, a0, b0);
        const uint32_t a1[4] = {code_pair((w0 >> 16) & 255u), code_pair((w1 >> 16) & 255u), code_pair(w0 >> 24), code_pair(w1 >> 24)};
        const uint32_t b1[2] = {x.z, x.w};
        mma_m16n8k16(c, a1, b1);
        const float s0 = scale_of((uint32_t)(e0 >> (8u * g)) & 255u), s1 = scale_of((uint32_t)(e1 >> (8u * g)) & 255u);
        acc[g][0] += __fmul_rn(s0, c[0]);
        acc[g][1] += __fmul_rn(s0, c[1]);
        acc[g][2] += __fmul_rn(s1, c[2]);
        acc[g][3] += __fmul_rn(s1, c[3]);
      }
#pragma unroll
      for (uint32_t i = 0; i < 16u; i++) w[i] = nw[i];
    }
#pragma unroll
    for (uint32_t r = 0; r < 2u; r++) {
      const uint32_t slot = slots[2u * tq + r];
      if (slot == kNoSlot) continue;
      uint16_t* const h = p.h + (uint64_t)slot * kMid + r_a + q;
#pragma unroll
      for (uint32_t u = 0; u < 2u; u++) {
        const uint32_t i = 2u * u + r;
        const float v = ((acc[0][i] + acc[1][i]) + (acc[4][i] + acc[5][i])) + ((acc[2][i] + acc[3][i]) + (acc[6][i] + acc[7][i]));
        h[8u * u] = f32_to_f16(clamped_relu2_f32(v, p.clamp) * 0.25f);
      }
    }
    __syncthreads(); /* the next item's slots and activations take the place of these */
    item = nx;
  }
}

}  // namespace

bool spk_mxfp4_batch_takes(const SpkExpertArgs* a) {
  const SpkWeight& w = a->experts;
  return w.format == SPK_FMT_MXFP4 && w.n == kMid && w.k == kLat && a->rows >= kBatchRows && !(a->flags & SPK_EXPERT_PREFILL);
}

SpkStatus spk_mxfp4_batch_w1(SpkRt* rt, const SpkExpertArgs* a) {
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_MXFP4>(rt, a, "K08 batch", p1, p2));
  const uint64_t items = ((uint64_t)p1.maxg + (uint64_t)p1.rows * p1.top_k / kRoutes) * kSubs, blocks = (uint64_t)rt->sm_count * kBlocks;
  spk_launch_alone(rt, k_expert_batch_mxfp4, (uint32_t)(items < blocks ? items : blocks), 128u, 4u * (kWords + 2u * (p1.maxg + 1u)), p1);
  return spk_launched(rt, "expert W1 mxfp4 batch");
}

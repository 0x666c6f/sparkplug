/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): prefill of W25 experts.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k07_ring.cu — K07 with the experts' hidden activations in a ring that fits L2 (docs/P4_P5_SPECS.md, P4).
 *
 * k_expert_gemm (k06_experts.cu) runs W1 for every route of a pass, then W2. Between the two lies h, 8 KB a
 * route: for a prompt of 8,139 tokens 564 MB a layer, written to DRAM and read back, more than the layer's
 * weights, in a scratch of 640 MiB. Here one grid runs both stages, W2 a few chunks behind W1, and h goes through
 * kRing places of a chunk each, 19 MB, which are used over and over.
 *
 * A chunk is up to 96 routes of one expert. Both stages cut it as k_expert_gemm cuts W1: an item is 24 tiles
 * of 16 output rows, one a warp, for all of the chunk's routes, in windows of 256 columns that the block
 * stages in shared memory. Eleven items make a chunk's h, two read it. The MMAs of a value, their columns and
 * the order of its sums are k_expert_gemm's, so y and out are too, bit for bit (as in k06_batch.cu: given that
 * an element of an MMA does not depend on the place of its row or column).
 *
 * The queue. Persistent blocks, one an SM, take items in order from a counter in device memory: first the
 * marks (every slot of y is stamped absent before anything is written there), then in step j the W1 items of
 * chunk j and the W2 items of chunk j − kLag. Two rules keep the ring sound:
 *
 *   - W2 of chunk c waits until all W1 items of chunk c have written: full[place] ≥ 11 · (lap + 1);
 *   - W1 of chunk c writes once both W2 items of chunk c − kRing have read: free[place] ≥ 2 · lap.
 *
 * An item waits only for items before it in the queue, and those are finished or in the hands of a block that
 * waits only for items before them: there is no deadlock, however many of the blocks are resident. Counts
 * go up behind a fence of all the block's threads, and a fence follows a wait (it also empties the SM's L1, where
 * a line of the place's last tenant could be left). The last block out sets the state back to zero. No test on the
 * device can be trusted to miss a fence that is not there: tools/p4_p5_proto's p4_order walks through the orders.
 *
 * The geometry is NemoChonk-Nano's, W25: W1 [4096, 768], W2 [768, 4096]. */
#include "k06_experts.cuh"

#ifndef SPK_K07_RING
#define SPK_K07_RING 24 /* places: chunks that are written, waiting or being read. A W2 item lasts about as long as six W1 items */
#endif
#ifndef SPK_K07_LAG
#define SPK_K07_LAG 4 /* steps W2 is behind W1: long enough that h is there when W2 wants it */
#endif

namespace {

constexpr uint32_t kMid = 4096, kLat = 768;
constexpr uint32_t kWarps = 24, kThreads = kWarps * 32u;
constexpr uint32_t kChunk = 96, kBatches = kChunk / 8u;  /* routes of a chunk, and their batches of eight */
constexpr uint32_t kRows = kWarps * 16u;                 /* output rows of an item */
constexpr uint32_t kWindow = 256;                        /* columns staged at once: 16 k-steps, 4 scale groups */
constexpr uint32_t kCodeWords = kRows * (kWindow / 16u), kScaleWords = kRows * (kWindow / 64u) / 2u, kActWords = kChunk * kWindow / 2u;
constexpr uint32_t kStage = kCodeWords + kScaleWords + kActWords;
constexpr uint32_t kRound = kStage / kRows / 8u * 8u;    /* routes per round of the epilogue, which reuses the staging area */
constexpr uint32_t kLines = kRows / 64u, kAtOnce = kWarps / kLines; /* lines of 64 rows an item has a route; routes the warps write at once */
constexpr uint32_t kItems1 = (kMid / 16u + kWarps - 1u) / kWarps, kItems2 = kLat / kRows, kStep = kItems1 + kItems2;
constexpr uint32_t kMarks = 16;                          /* items that stamp y */
constexpr uint32_t kRing = SPK_K07_RING, kLag = SPK_K07_LAG;
constexpr uint64_t kCodes = (uint64_t)kMid * kLat / 4u, kScales = (uint64_t)kMid * (kLat / 64u) * 2u; /* bytes of a matrix */
static_assert(kRing > kLag && kLat % kRows == 0 && kRound == 48u, "the ring and the epilogue");

/* Device memory, zero before the first launch and after each. */
struct RingState {
  uint32_t next;        /* the queue */
  uint32_t marked;      /* marks made */
  uint32_t left;        /* blocks that found the queue empty */
  uint32_t zero;
  uint32_t full[kRing]; /* W1 items a place has seen, of all its tenants */
  uint32_t free[kRing]; /* W2 items */
};
static_assert(sizeof(RingState) <= SPK_EXPERT_RING_BYTES, "the state the runtime keeps");

struct RingP {
  const uint8_t* rec; /* expert records */
  uint64_t stride;
  const uint16_t* a;  /* FP16 [rows, kLat] */
  uint16_t* h;        /* FP16 [kRing, kChunk, kMid] */
  float* y;           /* f32 [rows · top_k, kLat] */
  const int32_t* g_size;
  const int32_t* g_expert;
  const int32_t* g_count;
  const int32_t* g_token;
  const int32_t* g_slot;
  const float* g_weight;
  RingState* st;
  uint64_t wht_mask;
  float clamp;
  uint32_t rows, top_k, slots, n_experts, maxg;
};

struct Chunk {
  uint32_t expert, ent0, n_ent;
};

/* cp.async of 16 bytes of weights: they leave L2 first, h stays. n = 0: zeros. */
__device__ __forceinline__ void cp_weights(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "l"(spk_l2_policy_evict_first()));
}

/* Until *count has reached `want`. All threads of the block call it; behind it they see what was written
 * before the counts. `seen`: a word of shared memory. */
__device__ __forceinline__ void await(const uint32_t* count, uint32_t want, uint32_t* seen) {
  bool there;
  do {
    if (threadIdx.x == 0) *seen = *(const volatile uint32_t*)count;
    __syncthreads();
    there = *seen >= want;
    __syncthreads();
  } while (!there);
  __threadfence();
}
/* The other half: what the block has written and read is done before the count goes up. */
__device__ __forceinline__ void announce(uint32_t* count) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(count, 1u);
}

/* The sums of an item: output rows of the block's 24 tiles for the chunk's routes, by lane. A lane has rows
 * lane / 4 and lane / 4 + 8 of its warp's tile, and routes 2 · (lane % 4) and the next of every batch. */
template <int STAGE>
__device__ __forceinline__ void item_sums(float tot[kBatches][4], uint32_t* const smem, const RingP& p, const Chunk& c, uint32_t sub, const uint16_t* const h) {
  constexpr uint32_t K = STAGE == 1 ? kLat : kMid, N = STAGE == 1 ? kMid : kLat, G = K / 64u, RW = K / 16u;
  constexpr uint64_t CODES = STAGE == 1 ? 0u : kCodes + kScales, SCALES = CODES + kCodes;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  const uint32_t tile = sub * kWarps + warp;
  const bool rows_here = tile < N / 16u;
  const uint8_t* const rec = p.rec + (uint64_t)c.expert * p.stride;
  const uint32_t* const codes = (const uint32_t*)(rec + CODES) + tile * 16u * RW;
  const uint16_t* const scales = (const uint16_t*)(rec + SCALES) + tile * 16u * G;
  uint32_t* const cs = smem + warp * 16u * 16u;
  uint16_t* const ss = (uint16_t*)(smem + kCodeWords) + warp * 16u * 4u;
  uint32_t* const xs = smem + kCodeWords + kScaleWords;
  const uint32_t batches = (c.n_ent + 7u) / 8u;

  /* The routes this warp stages: r ≡ warp (mod 24). Their rows as word offsets, and a bit for each there is:
   * pointers would take the registers the sums need. */
  constexpr uint32_t MINE = kChunk / kWarps;
  const uint32_t* const x = (const uint32_t*)(STAGE == 1 ? p.a : h);
  uint32_t row[MINE], on = 0u;
#pragma unroll
  for (uint32_t i = 0; i < MINE; i++) {
    const uint32_t r = warp + i * kWarps;
    row[i] = 0u;
    if (r < c.n_ent) {
      const uint32_t t = (uint32_t)p.g_token[c.ent0 + r], s = (uint32_t)p.g_slot[c.ent0 + r];
      if (t < p.rows && s < p.top_k) {
        on |= 1u << i;
        row[i] = (STAGE == 1 ? t : r) * (K / 2u) + lane;
      }
    }
  }
#pragma unroll
  for (uint32_t b = 0; b < kBatches; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

  for (uint32_t w = 0; w < K / kWindow; w++) {
    /* The window, as k_expert_gemm stages it: activations as B fragments, code words by row, scales by row. */
#pragma unroll
    for (uint32_t i = 0; i < MINE; i++) {
      const uint32_t r = warp + i * kWarps;
      uint32_t* const dst = xs + ((r >> 3) * 16u * 32u + (lane >> 3) * 32u + (r & 7u) * 4u + (lane & 3u)) * 2u + ((lane >> 2) & 1u);
#pragma unroll
      for (uint32_t l = 0; l < 4u; l++) cp_async4z(dst + l * 256u, x + (row[i] + w * (kWindow / 2u) + l * 32u), (on >> i) & 1u ? 4u : 0u);
    }
    if (rows_here) {
#pragma unroll
      for (uint32_t i = 0; i < 2u; i++) {
        const uint32_t q = lane + 32u * i;
        cp_weights(cs + q * 4u, codes + (q / 4u) * RW + w * 16u + (q % 4u) * 4u);
      }
      cp_async4(ss + lane * 2u, scales + (lane / 2u) * G + w * 4u + (lane % 2u) * 2u);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    if (rows_here) {
      for (uint32_t g = 0; g < 4u; g++) {
        const float sl = f16_to_f32(ss[r_lo * 4u + g]), sh = f16_to_f32(ss[(r_lo + 8u) * 4u + g]);
        uint32_t a[4][4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) w25_fragment(a[j], cs[r_lo * 16u + g * 4u + j], cs[(r_lo + 8u) * 16u + g * 4u + j], tq);
        const unsigned long long* const xb = (const unsigned long long*)xs + g * 4u * 32u + lane;
#pragma unroll
        for (uint32_t b = 0; b < kBatches; b++) {
          if (b >= batches) break;
          float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (uint32_t j = 0; j < 4u; j++) {
            const unsigned long long x = xb[b * 16u * 32u + j * 32u];
            const uint32_t f[2] = {(uint32_t)x, (uint32_t)(x >> 32)};
            mma_m16n8k16(v, a[j], f);
          }
          tot[b][0] = fmaf(sl, v[0], tot[b][0]);
          tot[b][1] = fmaf(sl, v[1], tot[b][1]);
          tot[b][2] = fmaf(sh, v[2], tot[b][2]);
          tot[b][3] = fmaf(sh, v[3], tot[b][3]);
        }
      }
    }
    __syncthreads();
  }
}

/* The epilogue: the sums through shared memory into lines of 64 rows, a warp a line. STAGE 1: the clamped ReLU²
 * and the rotation, into h. STAGE 2: times the route's weight, into y. */
template <int STAGE>
__device__ __forceinline__ void item_write(const float tot[kBatches][4], uint32_t* const smem, const RingP& p, const Chunk& c, uint32_t sub, uint16_t* const h) {
  constexpr uint32_t N = STAGE == 1 ? kMid : kLat;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  float* const red = (float*)smem;
  const uint32_t batches = (c.n_ent + 7u) / 8u;
  for (uint32_t rd = 0; rd * kRound < batches * 8u; rd++) {
#pragma unroll
    for (uint32_t b = 0; b < kBatches; b++) {
      if (b * 8u / kRound != rd) continue;
      float* const dst = red + (b * 8u % kRound + 2u * tq) * kRows + warp * 16u + r_lo;
      dst[0] = tot[b][0];
      dst[kRows] = tot[b][1];
      dst[8] = tot[b][2];
      dst[kRows + 8u] = tot[b][3];
    }
    __syncthreads();
    const uint32_t line = warp % kLines, n = sub * kRows + line * 64u + 2u * lane;
    for (uint32_t rr = warp / kLines; rr < kRound; rr += kAtOnce) {
      const uint32_t m = rd * kRound + rr;
      uint32_t t = 0, s = 0;
      bool ok = m < c.n_ent && n < N;
      if (ok) {
        t = (uint32_t)p.g_token[c.ent0 + m];
        s = (uint32_t)p.g_slot[c.ent0 + m];
        ok = t < p.rows && s < p.top_k;
      }
      const float* const from = red + rr * kRows + line * 64u + 2u * lane;
      float v0 = from[0], v1 = from[1];
      if (STAGE == 1) {
        v0 = clamped_relu2_f32(v0, p.clamp) * 0.25f;
        v1 = clamped_relu2_f32(v1, p.clamp) * 0.25f;
        if ((p.wht_mask >> (2u * lane)) & 1ull) v0 = -v0;
        if ((p.wht_mask >> (2u * lane + 1u)) & 1ull) v1 = -v1;
        float ha = v0 + v1, hb = v0 - v1;
#pragma unroll
        for (uint32_t st = 0; st < 5u; st++) {
          const float pa = __shfl_xor_sync(0xFFFFFFFFu, ha, 1u << st), pb = __shfl_xor_sync(0xFFFFFFFFu, hb, 1u << st);
          const bool upper = (lane >> st) & 1u;
          ha = upper ? pa - ha : ha + pa;
          hb = upper ? pb - hb : hb + pb;
        }
        if (ok) *(uint32_t*)(h + (uint64_t)m * kMid + n) = (uint32_t)f32_to_f16(ha * 0.125f) | ((uint32_t)f32_to_f16(hb * 0.125f) << 16);
      } else if (ok) {
        const float w = p.g_weight[c.ent0 + m];
        *(unsigned long long*)(p.y + ((uint64_t)t * p.top_k + s) * kLat + n) =
            (unsigned long long)__float_as_uint(v0 * w * 4.0f) | ((unsigned long long)__float_as_uint(v1 * w * 4.0f) << 32);
      }
    }
    __syncthreads();
  }
}

/* Shared, 4-byte words: the staging area [kStage], then the epilogue's | take | seen | pre[2 · (maxg + 1)]. */
__global__ void __launch_bounds__(kThreads, 1) k_expert_ring(RingP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x;
  uint32_t* const take = smem + kStage;
  uint32_t* const seen = take + 1;
  uint32_t* const pre = seen + 1; /* pre[2g], pre[2g + 1]: the chunks and entries before group g */
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  if (tid == 0) {
    uint32_t chunks = 0, entries = 0;
    for (uint32_t g = 0; g < size; g++) {
      pre[2u * g] = chunks;
      pre[2u * g + 1u] = entries;
      const uint32_t n = min((uint32_t)max(p.g_count[g], 0), p.slots - entries);
      chunks += (n + kChunk - 1u) / kChunk;
      entries += n;
    }
    pre[2u * size] = chunks;
    pre[2u * size + 1u] = entries;
    take[0] = atomicAdd(&p.st->next, 1u);
  }
  __syncthreads();
  const uint32_t chunks = pre[2u * size], total = kMarks + (chunks ? (chunks + kLag) * kStep : 0u);

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    uint32_t nx = 0u; /* thread 0: the item after this one, on its way during the epilogue */
    if (item < kMarks) {
      for (uint32_t i = item * kThreads + tid; i < p.rows * p.top_k; i += kMarks * kThreads) ((uint32_t*)p.y)[(uint64_t)i * kLat] = kAbsent;
      announce(&p.st->marked);
      if (tid == 0) nx = atomicAdd(&p.st->next, 1u);
    } else {
      const uint32_t j = (item - kMarks) / kStep, r = (item - kMarks) % kStep;
      const bool first = r < kItems1;
      const uint32_t ch = first ? j : j - kLag; /* W2 before its first chunk: past the last one */
      if (ch < chunks) {
        uint32_t g = 0, hi = size; /* pre[2g] ≤ ch < pre[2 · hi] */
        while (hi - g > 1u) {
          const uint32_t mid = (g + hi) / 2u;
          if (pre[2u * mid] <= ch) {
            g = mid;
          } else {
            hi = mid;
          }
        }
        Chunk c;
        c.expert = (uint32_t)p.g_expert[g];
        c.ent0 = pre[2u * g + 1u] + (ch - pre[2u * g]) * kChunk;
        c.n_ent = min(kChunk, pre[2u * g + 3u] - c.ent0);
        if (c.expert >= p.n_experts) c.expert = c.n_ent = 0u; /* none of its routes, but its counts */
        const uint32_t place = ch % kRing, lap = ch / kRing;
        uint16_t* const h = p.h + (uint64_t)place * (kChunk * kMid);
        float tot[kBatches][4];
        if (first) {
          item_sums<1>(tot, smem, p, c, r, h);
          if (tid == 0) nx = atomicAdd(&p.st->next, 1u);
          await(&p.st->free[place], kItems2 * lap, seen);
          item_write<1>(tot, smem, p, c, r, h);
          announce(&p.st->full[place]);
        } else {
          if (lap == 0) await(&p.st->marked, kMarks, seen);
          await(&p.st->full[place], kItems1 * (lap + 1u), seen);
          item_sums<2>(tot, smem, p, c, r - kItems1, h);
          if (tid == 0) nx = atomicAdd(&p.st->next, 1u);
          item_write<2>(tot, smem, p, c, r - kItems1, h);
          announce(&p.st->free[place]);
        }
      } else if (tid == 0) {
        nx = atomicAdd(&p.st->next, 1u);
      }
    }
    __syncthreads();
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
  /* A count goes up by an add whose result nobody takes, so this block's last one may still be on its way. The
   * first fence puts it before the block's sign-out, the second the zeros behind all sign-outs: an add that came
   * after the zeros would be a false count in the next launch. */
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&p.st->left, 1u) + 1u == gridDim.x) {
      __threadfence();
      uint32_t* const st = (uint32_t*)p.st;
      for (uint32_t i = 0; i < sizeof(RingState) / 4u; i++) st[i] = 0u;
    }
  }
}

}  // namespace

uint32_t spk_expert_ring_slots() { return kRing * kChunk; }

bool spk_expert_ring_takes(const SpkExpertArgs* a) {
  const SpkWeight& w = a->experts;
  return w.format == SPK_FMT_W25Q2 && w.n == kMid && w.k == kLat && (uint64_t)a->chunk_rows * a->top_k >= kRing * kChunk && (((uintptr_t)w.dev | w.stride_bytes) & 15u) == 0;
}

SpkStatus spk_expert_ring(SpkRt* rt, const SpkExpertArgs* a, void* state) {
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_W25>(rt, a, "K07 ring", p1, p2));
  SPK_REQUIRE(rt, state && spk_expert_ring_takes(a), "K07 ring: h has room for %u slots, the ring needs %u, or the experts are not W25 [%u, %u]", a->chunk_rows * a->top_k, kRing * kChunk, kMid, kLat);
  RingP p;
  p.rec = p1.rec;
  p.stride = p1.stride;
  p.a = p1.x;
  p.h = p1.h;
  p.y = p1.y;
  p.g_size = p1.g_size;
  p.g_expert = p1.g_expert;
  p.g_count = p1.g_count;
  p.g_token = p1.g_token;
  p.g_slot = p1.g_slot;
  p.g_weight = p1.g_weight;
  p.st = (RingState*)state;
  p.wht_mask = p1.wht_mask;
  p.clamp = p1.clamp;
  p.rows = p1.rows;
  p.top_k = p1.top_k;
  p.slots = p1.slots;
  p.n_experts = p1.n_experts;
  p.maxg = p1.maxg;
  const uint32_t smem = 4u * (kStage + 2u + 2u * (p.maxg + 1u));
  SPK_REQUIRE(rt, smem <= 98304u, "K07 ring: %u bytes of shared memory for %u experts", smem, p.maxg);
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_expert_ring, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    allowed = true;
  }
  spk_launch(rt, k_expert_ring, (uint32_t)rt->sm_count, kThreads, smem, p);
  SPK_TRY(spk_launched(rt, "expert ring"));
  return spk_expert_reduce_launch(rt, a, kLat);
}

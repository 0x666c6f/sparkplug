/* k13_screen.cu — K13's Q2 screen of the head and its exact rescore: SPK_HEAD_SCREEN |
 * SPK_HEAD_RESCORE (CUDA_KERNELS.md K13; semantics: sparkplug-core/src/reference/k13.rs `head`,
 * reproduced bit for bit — approximate logits, candidate lists, control block; tests/head_screen.rs).
 *
 * Per activation row r of the call:
 *
 *   approx[r][i]  Σ_c q2(i, c) · x[r][c] over the columns in order from −0.0 (Rust's f32 Sum), the
 *                 weight fp16(code · step + offset) as q2_decode computes it (an f32 product, an
 *                 f32 sum, one rounding to FP16), the BF16 activation as f32. A weight has 11
 *                 significant bits and an activation 8, so their product is exact in f32 unless
 *                 it is below 2^-126 (an activation under 2^-102): fmaf(w, x, acc) is the
 *                 reference's acc + w · x to the bit.
 *   candidates    ranked by approx descending, ties to the lower id: rank < min_rank and every row
 *                 with approx >= best − margin, in rank order, the first `cap` of them. More than
 *                 `cap` sets SCREEN_OVERFLOW, which the call clears first.
 *   exact         their INT4-g32 logits by the device full head's arithmetic (head_rescore.cuh):
 *                 the bits K13's FULL path gives the same row on the same call.
 *   ctl           cand_count[r]; NUMERIC_FAULT on a non-finite exact logit. Only the first
 *                 cand_count[r] entries of a row of cand_ids and cand_logits are written.
 *
 * A NaN approximate logit (a non-finite activation or screen parameter) is never a candidate and
 * raises NUMERIC_FAULT; the reference's order is not defined there.
 *
 * Launches, nothing read back by the host:
 *
 *   k_head_screen<R>  <<<⌈tiles/64⌉, 512>>>  a thread per (tile, row pair j, j + 8): both rows'
 *                     codes are the same two 16-byte words per 64 columns (layouts::q2_pos), so a
 *                     warp reads four tiles' 256 bytes whole. Two codes of a row at a time through
 *                     its 4-entry FP16 table (`__byte_perm`, as K06's w25_pair). Writes approx and
 *                     the block's maximum per activation row.
 *   k_head_collect    <<<(16, rows), 1024>>>  best = the largest block maximum; lo = min(best −
 *                     margin, the min_rank-th largest block maximum). min_rank blocks reach that
 *                     maximum, so the min_rank best rows are >= lo, as is every row within the
 *                     margin: the rows >= lo, appended unordered as 64-bit rank keys.
 *   k_head_order      <<<rows, 1024>>>  sorts them (bitonic, shared memory) and keeps the prefix of
 *                     candidates: ids, count, overflow. A row with more than kTMax rows >= lo (a
 *                     flat one: x = 0, say) takes an exact slow path instead — bisection for the
 *                     key of the last candidate, then its ties in id order.
 *   k_rescore_*       head_rescore.cuh.
 *
 * Per-row bases are resolved on the host and passed in pointer arrays (common.cuh, SpkGroupsView).
 */
#include "head_rescore.cuh"

#ifndef SPK_L2HINT_K13
#define SPK_L2HINT_K13 0 /* spk_ld_weight: the Q2 screen's code and parameter words (common.cuh) */
#endif
#define K13_LDW(ptr) spk_ld_weight<SPK_L2HINT_K13>(ptr)

namespace {

constexpr uint32_t kScreenThreads = 512;
constexpr uint32_t kScreenTiles = kScreenThreads / 8u; /* a thread per (tile, row pair) */
constexpr uint32_t kMaxBlocks = SPK_SCREEN_MAX_BLOCKS;
constexpr uint32_t kTMax = SPK_SCREEN_TMAX;
constexpr uint32_t kCollectBlocks = 16;
constexpr uint32_t kOrderThreads = 1024;

/* rt->screen_scratch: what the launches of one call pass each other. */
struct Scratch {
  float maxima[kRows][kMaxBlocks];
  uint32_t count[kRows];
  float thr[kRows];
  unsigned long long keys[kRows][kTMax];
};
static_assert(sizeof(Scratch) <= SPK_SCREEN_SCRATCH_BYTES, "rt_internal.h: SPK_SCREEN_SCRATCH_BYTES");

/* ---- keys -------------------------------------------------------------------------------------- */

/* A non-NaN float's place in the order of `>=`: −0.0 as +0.0, as partial_cmp has them Equal. */
__device__ __forceinline__ uint32_t order_key(float a) {
  uint32_t u = __float_as_uint(a);
  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Ascending order of these is rank order: approx descending, then id ascending. */
__device__ __forceinline__ unsigned long long rank_key(float a, uint32_t i) { return ((unsigned long long)~order_key(a) << 32) | i; }

constexpr unsigned long long kNoKey = ~0ull; /* sorts after every rank key */

/* ---- k_head_screen ------------------------------------------------------------------------------ */

struct HScreenP {
  const uint4* codes;      /* Q2G64_CODES: per (tile, group of 64) 64 words = 16 uint4 */
  const uint32_t* params;  /* Q2G64_PARAMS: per (tile, group, row) FP16 step | FP16 offset << 16 */
  const uint16_t* x[kRows];
  float* approx[kRows];    /* V floats per row */
  float* maxima[kRows];
  uint32_t* count[kRows];  /* zeroed here for k_head_collect */
  SpkStepCtl* ctl;         /* SCREEN_OVERFLOW cleared here */
  uint32_t tiles, groups, d, rows;
};

/* fp16(q · step + offset) as q2_decode computes it: an f32 product, an f32 sum, one rounding. */
__device__ __forceinline__ uint32_t q2_half(float q, float step, float off) { return (uint32_t)f32_to_f16(__fadd_rn(__fmul_rn(q, step), off)); }

/* A row's codes 0 … 3 as FP16 in the eight bytes {lo, hi}: code q is bytes 2q, 2q + 1. */
__device__ __forceinline__ void q2_table(uint32_t param, uint32_t& lo, uint32_t& hi) {
  const float step = f16_to_f32((uint16_t)(param & 0xFFFFu)), off = f16_to_f32((uint16_t)(param >> 16));
  lo = q2_half(0.0f, step, off) | (q2_half(1.0f, step, off) << 16);
  hi = q2_half(2.0f, step, off) | (q2_half(3.0f, step, off) << 16);
}

__device__ __forceinline__ float half_lo(uint32_t h) { return f16_to_f32((uint16_t)(h & 0xFFFFu)); }
__device__ __forceinline__ float half_hi(uint32_t h) { return f16_to_f32((uint16_t)(h >> 16)); }

template <int R>
__global__ void __launch_bounds__(kScreenThreads, 2) k_head_screen(HScreenP p) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : 4u;
  extern __shared__ float xs[]; /* [d][RP]: x as f32, padded rows zero */
  __shared__ float wmax[kScreenThreads / 32u][R];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t tile = blockIdx.x * kScreenTiles + (tid >> 3), j = tid & 7u;
  const bool live = tile < p.tiles;
  /* Rows j and j + 8 of the tile: words half·32 + 4j + q of each (tile, group), q = 0 … 3 — one
   * uint4 per half; in each byte, bit pairs 0 and 1 are row j's, 2 and 3 row j + 8's. */
  const uint4* cw = p.codes + (uint64_t)tile * p.groups * 16u + j;
  const uint32_t* pw = p.params + (uint64_t)tile * p.groups * 16u + j;
  /* The first group's weights before the wait for x: no kernel writes them. */
  uint4 n0 = make_uint4(0u, 0u, 0u, 0u), n1 = n0;
  uint32_t np0 = 0, np1 = 0;
  if (live) {
    n0 = K13_LDW(cw);
    n1 = K13_LDW(cw + 8);
    np0 = K13_LDW(pw);
    np1 = K13_LDW(pw + 8);
  }
  spk_pdl_wait();
  if (blockIdx.x == 0u) {
    if (tid < p.rows) *row_of(p.count, tid) = 0u;
    if (tid == 0u && p.ctl) atomicAnd(&p.ctl->flags_out, ~(uint32_t)SPK_CTL_SCREEN_OVERFLOW);
  }
#pragma unroll
  for (uint32_t m = 0; m < RP; m++) {
    const uint16_t* xm = m < (uint32_t)R ? row_of(p.x, m) : nullptr;
    for (uint32_t c = tid; c < p.d; c += kScreenThreads) xs[c * RP + m] = m < (uint32_t)R ? bf16_to_f32(xm[c]) : 0.0f;
  }
  __syncthreads();
  spk_pdl_trigger();

  float a0[R], a1[R];
#pragma unroll
  for (int m = 0; m < R; m++) a0[m] = a1[m] = -0.0f; /* the neutral element of Rust's f32 Sum */
  if (live) {
    for (uint32_t g = 0; g < p.groups; g++) {
      const uint4 c0 = n0, c1 = n1;
      const uint32_t pc0 = np0, pc1 = np1;
      if (g + 1u < p.groups) {
        n0 = K13_LDW(cw + (g + 1u) * 16u);
        n1 = K13_LDW(cw + (g + 1u) * 16u + 8u);
        np0 = K13_LDW(pw + (g + 1u) * 16u);
        np1 = K13_LDW(pw + (g + 1u) * 16u + 8u);
      }
      uint32_t lo0, hi0, lo1, hi1;
      q2_table(pc0, lo0, hi0);
      q2_table(pc1, lo1, hi1);
      const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      const float* xg = xs + g * 64u * RP;
#pragma unroll
      for (uint32_t b = 0; b < 4u; b++) {
        /* Columns 16b … 16b + 15: half b/2; column 16b + e and 16b + e + 8 (e < 8) are the codes
         * at bits s and s + 8 of word e/2, s = 2(e mod 2) + 16(b mod 2) (+4 for row j + 8). */
        uint32_t h0[8], h1[8];
#pragma unroll
        for (uint32_t e = 0; e < 8u; e++) {
          const uint32_t t = w[(b >> 1) * 4u + (e >> 1)] >> (2u * (e & 1u) + 16u * (b & 1u));
          h0[e] = __byte_perm(lo0, hi0, (t & 0x0303u) * 0x22u + 0x1010u);
          h1[e] = __byte_perm(lo1, hi1, ((t >> 4) & 0x0303u) * 0x22u + 0x1010u);
        }
#pragma unroll
        for (uint32_t cc = 0; cc < 16u; cc++) {
          const uint32_t c = 16u * b + cc;
          const float w0 = cc < 8u ? half_lo(h0[cc & 7u]) : half_hi(h0[cc & 7u]);
          const float w1 = cc < 8u ? half_lo(h1[cc & 7u]) : half_hi(h1[cc & 7u]);
          if constexpr (RP == 4u) {
            const float4 xv = *(const float4*)(xg + c * 4u);
            a0[0] = fmaf(w0, xv.x, a0[0]);
            a1[0] = fmaf(w1, xv.x, a1[0]);
            a0[1] = fmaf(w0, xv.y, a0[1]);
            a1[1] = fmaf(w1, xv.y, a1[1]);
            a0[2] = fmaf(w0, xv.z, a0[2]);
            a1[2] = fmaf(w1, xv.z, a1[2]);
            if constexpr (R > 3) {
              a0[R - 1] = fmaf(w0, xv.w, a0[R - 1]);
              a1[R - 1] = fmaf(w1, xv.w, a1[R - 1]);
            }
          } else if constexpr (RP == 2u) {
            const float2 xv = *(const float2*)(xg + c * 2u);
            a0[0] = fmaf(w0, xv.x, a0[0]);
            a1[0] = fmaf(w1, xv.x, a1[0]);
            a0[R - 1] = fmaf(w0, xv.y, a0[R - 1]);
            a1[R - 1] = fmaf(w1, xv.y, a1[R - 1]);
          } else {
            const float xv = xg[c];
            a0[0] = fmaf(w0, xv, a0[0]);
            a1[0] = fmaf(w1, xv, a1[0]);
          }
        }
      }
    }
    const uint32_t row = tile * 16u + j;
#pragma unroll
    for (int m = 0; m < R; m++) {
      float* am = row_of(p.approx, (uint32_t)m);
      am[row] = a0[m];
      am[row + 8u] = a1[m];
    }
  }
  /* The block's maximum per activation row; NaN is never a maximum (fmaxf). */
#pragma unroll
  for (int m = 0; m < R; m++) {
    float mv = live ? fmaxf(a0[m], a1[m]) : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
    if (lane == 0) wmax[warp][m] = mv;
  }
  __syncthreads();
  if (tid < (uint32_t)R) {
    float b = -INFINITY;
    for (uint32_t w = 0; w < kScreenThreads / 32u; w++) b = fmaxf(b, wmax[w][tid]);
    row_of(p.maxima, tid)[blockIdx.x] = b;
  }
}

/* ---- k_head_collect ----------------------------------------------------------------------------- */

struct CollectP {
  const float* approx[kRows];
  const float* maxima[kRows];
  uint32_t* count[kRows];
  unsigned long long* keys[kRows];
  float* thr[kRows];       /* best − margin, for k_head_order */
  SpkStepCtl* ctl;         /* NUMERIC_FAULT on a NaN approximate logit */
  float margin;
  uint32_t v, blocks, min_rank; /* blocks: k_head_screen's grid */
};

__global__ void __launch_bounds__(1024) k_head_collect(CollectP p) {
  spk_pdl_entry();
  __shared__ float mx[kMaxBlocks];
  __shared__ float s_best, s_kth;
  const uint32_t m = blockIdx.y, tid = threadIdx.x, lane = tid & 31u;
  const float* maxima = row_of(p.maxima, m);
  for (uint32_t i = tid; i < p.blocks; i += blockDim.x) mx[i] = maxima[i];
  if (tid == 0) {
    s_best = -INFINITY;
    /* No rank bound: the margin alone. Fewer blocks than min_rank: every row. */
    s_kth = p.min_rank == 0u ? INFINITY : -INFINITY;
  }
  __syncthreads();
  /* Block i's maximum ranks after the larger ones and the equal ones of lower blocks. */
  for (uint32_t i = tid; i < p.blocks; i += blockDim.x) {
    const float v = mx[i];
    uint32_t rank = 0;
    for (uint32_t k = 0; k < p.blocks; k++) {
      const float u = mx[k];
      rank += (u > v || (u == v && k < i)) ? 1u : 0u;
    }
    if (rank == 0u) s_best = v;
    if (rank + 1u == p.min_rank) s_kth = v;
  }
  __syncthreads();
  const float thr = __fsub_rn(s_best, p.margin);
  const float lo = fminf(thr, s_kth);
  if (blockIdx.x == 0u && tid == 0u) *row_of(p.thr, m) = thr;

  const float* a = row_of(p.approx, m);
  uint32_t* count = row_of(p.count, m);
  unsigned long long* keys = row_of(p.keys, m);
  const uint32_t per = (p.v + gridDim.x - 1u) / gridDim.x;
  const uint32_t b0 = blockIdx.x * per, b1 = min(b0 + per, p.v);
  bool nan = false;
  for (uint32_t i0 = b0; i0 < b1; i0 += blockDim.x) {
    const uint32_t i = i0 + tid;
    const float x = i < b1 ? a[i] : -INFINITY;
    nan |= isnan(x);
    const bool pass = i < b1 && x >= lo;
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pass);
    if (bal == 0u) continue;
    uint32_t base = 0;
    if (lane == 0) base = atomicAdd(count, (uint32_t)__popc(bal));
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    const uint32_t pos = base + (uint32_t)__popc(bal & ((1u << lane) - 1u));
    if (pass && pos < kTMax) keys[pos] = rank_key(x, i);
  }
  if (nan && p.ctl) atomicOr(&p.ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
}

/* ---- k_head_order ------------------------------------------------------------------------------- */

struct OrderP {
  const float* approx[kRows];
  const uint32_t* count[kRows];
  const unsigned long long* keys[kRows];
  const float* thr[kRows];
  uint32_t* ids[kRows];    /* cand_ids row starts */
  uint32_t* cand_count[kRows]; /* &ctl->cand_count[m] */
  SpkStepCtl* ctl;
  uint32_t v, cap, min_rank;
};

/* Ascending bitonic sort of s[0, n2), n2 a power of two; every thread of the block calls it. */
__device__ void bitonic_sort(unsigned long long* s, uint32_t n2) {
  for (uint32_t size = 2; size <= n2; size <<= 1) {
    for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
      for (uint32_t t = threadIdx.x; t < n2 / 2u; t += blockDim.x) {
        const uint32_t i = 2u * stride * (t / stride) + (t % stride), k = i + stride;
        const unsigned long long a = s[i], b = s[k];
        if ((a > b) == ((i & size) == 0u)) {
          s[i] = b;
          s[k] = a;
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ uint32_t pow2_at_least(uint32_t n) {
  uint32_t p = 2u;
  while (p < n) p <<= 1;
  return p;
}

/* Block-wide sum of one value per thread; every thread gets it. */
__device__ __forceinline__ uint32_t block_sum(uint32_t v, uint32_t* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
  __syncthreads();
  uint32_t t = 0;
  for (uint32_t w = 0; w < blockDim.x / 32u; w++) t += red[w];
  __syncthreads();
  return t;
}

/* How many non-NaN approximate logits of the row have a key >= k. */
__device__ uint32_t count_at_least(const float* a, uint32_t v, uint32_t k, uint32_t* red) {
  uint32_t c = 0;
  for (uint32_t i = threadIdx.x; i < v; i += blockDim.x) {
    const float x = a[i];
    c += (!isnan(x) && order_key(x) >= k) ? 1u : 0u;
  }
  return block_sum(c, red);
}

__global__ void __launch_bounds__(kOrderThreads) k_head_order(OrderP p) {
  spk_pdl_entry();
  __shared__ unsigned long long s[kTMax];
  __shared__ uint32_t red[32], s_fill;
  const uint32_t m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t total = *row_of(p.count, m);
  const uint32_t kthr = order_key(*row_of(p.thr, m));
  uint32_t n, n_s;
  if (total <= kTMax) {
    /* Every candidate is among the `total` rows >= lo, and the candidates are a prefix of them
     * in rank order: the first min_rank, and those >= best − margin. */
    const unsigned long long* keys = row_of(p.keys, m);
    const uint32_t n2 = pow2_at_least(total);
    for (uint32_t i = tid; i < n2; i += blockDim.x) s[i] = i < total ? keys[i] : kNoKey;
    __syncthreads();
    bitonic_sort(s, n2);
    uint32_t c = 0;
    for (uint32_t i = tid; i < total; i += blockDim.x) c += ~(uint32_t)(s[i] >> 32) >= kthr ? 1u : 0u;
    const uint32_t c_thr = block_sum(c, red);
    n_s = max(min(p.min_rank, total), c_thr);
  } else {
    /* More rows >= lo than the buffer holds (`cap` <= kTMax, so they are not all candidates or
     * the row overflows): the first min(n_s, cap) in rank order, exactly, from the row. */
    const float* a = row_of(p.approx, m);
    const uint32_t valid = count_at_least(a, p.v, 0u, red);
    const uint32_t c_thr = count_at_least(a, p.v, kthr, red);
    n_s = max(min(p.min_rank, valid), c_thr);
    const uint32_t want = min(n_s, p.cap);
    /* The key of the want-th candidate: the largest k with at least `want` keys >= k. */
    uint32_t k = 0;
    for (int bit = 31; bit >= 0 && want > 0u; bit--) {
      const uint32_t t = k | (1u << bit);
      if (count_at_least(a, p.v, t, red) >= want) k = t;
    }
    if (tid == 0) s_fill = 0u;
    __syncthreads();
    /* The keys above it, unordered, then its ties in increasing id until `want`. */
    for (uint32_t i = tid; i < p.v && want > 0u; i += blockDim.x) {
      const float x = a[i];
      if (!isnan(x) && order_key(x) > k) s[atomicAdd(&s_fill, 1u)] = rank_key(x, i);
    }
    __syncthreads();
    for (uint32_t i0 = 0; i0 < p.v && s_fill < want; i0 += blockDim.x) {
      const uint32_t i = i0 + tid;
      const float x = i < p.v ? a[i] : NAN;
      const bool tie = !isnan(x) && order_key(x) == k;
      const uint32_t bal = __ballot_sync(0xFFFFFFFFu, tie);
      if (lane == 0) red[warp] = (uint32_t)__popc(bal);
      __syncthreads();
      uint32_t before = 0, all = 0;
      for (uint32_t w = 0; w < blockDim.x / 32u; w++) {
        before += w < warp ? red[w] : 0u;
        all += red[w];
      }
      const uint32_t pos = s_fill + before + (uint32_t)__popc(bal & ((1u << lane) - 1u));
      if (tie && pos < want) s[pos] = rank_key(x, i);
      __syncthreads();
      if (tid == 0) s_fill = min(s_fill + all, want);
      __syncthreads();
    }
    const uint32_t n2 = pow2_at_least(want);
    for (uint32_t i = want + tid; i < n2; i += blockDim.x) s[i] = kNoKey;
    __syncthreads();
    bitonic_sort(s, n2);
  }
  n = min(n_s, p.cap);
  uint32_t* ids = row_of(p.ids, m);
  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];
  if (tid == 0) {
    *row_of(p.cand_count, m) = n;
    if (n_s > p.cap) atomicOr(&p.ctl->flags_out, (uint32_t)SPK_CTL_SCREEN_OVERFLOW);
  }
}

bool aligned(const void* ptr, uintptr_t a) { return ((uintptr_t)ptr & (a - 1u)) == 0u; }

template <int R>
SpkStatus launch_head_screen(SpkRt* rt, const HScreenP& p, uint32_t blocks) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : 4u;
  const uint32_t smem = p.d * RP * 4u;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_head_screen<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(SPK_M2_SCREEN_MAX_D * 4u * 4u)));
    allowed = true;
  }
  spk_launch(rt, k_head_screen<R>, blocks, kScreenThreads, smem, p);
  return spk_launched(rt, "K13 screen");
}

}  // namespace

SpkStatus spk_head_q2_screen(SpkRt* rt, const SpkHeadArgs* a) {
  const uint32_t v = a->head.n, d = a->head.k, rows = a->rows, cap = a->cap;
  const bool rescore = (a->ops & SPK_HEAD_RESCORE) != 0;
  if (!(a->ops & SPK_HEAD_SCREEN)) return spk_fail(rt, SPK_E_UNSUPPORTED, "K13: RESCORE without SCREEN");
  SPK_REQUIRE(rt, a->head.format == SPK_FMT_INT4G32_T16 && a->q2_codes.format == SPK_FMT_Q2G64_CODES && a->q2_params.format == SPK_FMT_Q2G64_PARAMS,
              "K13 screen: needs an INT4-g32 head and its Q2 codes and parameters");
  const uint32_t tiles = v / 16u, groups32 = d / 32u, groups64 = d / 64u;
  const uint32_t blocks = (tiles + kScreenTiles - 1u) / kScreenTiles;
  SPK_REQUIRE(rt, v > 0 && v % 16u == 0 && d > 0 && d % 64u == 0 && d <= SPK_M2_SCREEN_MAX_D && blocks <= kMaxBlocks,
              "K13 screen: head [%u x %u] (rows in 16s up to %u, columns in 64s up to %u)", v, d, kMaxBlocks * kScreenTiles * 16u, (uint32_t)SPK_M2_SCREEN_MAX_D);
  const uint64_t stride = spk_up((uint64_t)groups32 * 296u, 128);
  SPK_REQUIRE(rt, a->head.dev && a->head.bytes >= (uint64_t)tiles * stride && a->head.stride_bytes == stride, "K13 screen: the head tensor does not match its shape");
  SPK_REQUIRE(rt, a->q2_codes.dev && a->q2_params.dev && a->q2_codes.bytes >= (uint64_t)v * d / 4u && a->q2_params.bytes >= (uint64_t)v * d / 16u,
              "K13 screen: the Q2 tensors do not match the head's shape");
  SPK_REQUIRE(rt, rows >= 1 && rows <= kRows && a->row_sel == SPK_ROWS_ALL, "K13 screen: %u rows (1..=%u, all rows)", rows, kRows);
  SPK_REQUIRE(rt, a->x && a->ctl, "K13 screen: needs x and the step control block");
  if (!a->approx) return spk_fail(rt, SPK_E_UNSUPPORTED, "K13 screen: the device screen needs the approx scratch");
  if (rescore) {
    SPK_REQUIRE(rt, cap >= 1 && cap <= SPK_M2_SCREEN_CAP && a->cand_ids && a->cand_logits, "K13 screen: cap %u (1..=%u) and the candidate buffers", cap,
                (uint32_t)SPK_M2_SCREEN_CAP);
    SPK_REQUIRE(rt, a->margin >= 0.0f && isfinite(a->margin), "K13 screen: margin %g", (double)a->margin);
  }
  if (!aligned(a->head.dev, 16) || !aligned(a->q2_codes.dev, 16) || !aligned(a->q2_params.dev, 4) || !aligned(a->x, 4) || !aligned(a->approx, 4) ||
      !aligned(a->cand_ids, 4) || !aligned(a->cand_logits, 4))
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K13 screen: the head and Q2 codes must be 16-byte aligned, every other buffer 4-byte aligned");

  Scratch* sc = (Scratch*)rt->screen_scratch;
  const uint16_t* xr[kRows] = {};
  float* ar[kRows] = {};
  for (uint32_t m = 0; m < rows; m++) {
    xr[m] = (const uint16_t*)a->x + (uint64_t)m * d;
    ar[m] = (float*)a->approx + (uint64_t)m * v;
  }
  HScreenP sp = {};
  sp.codes = (const uint4*)a->q2_codes.dev;
  sp.params = (const uint32_t*)a->q2_params.dev;
  for (uint32_t m = 0; m < kRows; m++) {
    sp.x[m] = xr[m];
    sp.approx[m] = ar[m];
    sp.maxima[m] = sc->maxima[m];
    sp.count[m] = &sc->count[m];
  }
  sp.ctl = a->ctl;
  sp.tiles = tiles;
  sp.groups = groups64;
  sp.d = d;
  sp.rows = rows;
  switch (rows) {
    case 1: SPK_TRY(launch_head_screen<1>(rt, sp, blocks)); break;
    case 2: SPK_TRY(launch_head_screen<2>(rt, sp, blocks)); break;
    case 3: SPK_TRY(launch_head_screen<3>(rt, sp, blocks)); break;
    default: SPK_TRY(launch_head_screen<4>(rt, sp, blocks)); break;
  }
  if (!rescore) return SPK_OK;

  CollectP cp = {};
  OrderP op = {};
  RescoreP rp = {};
  uint32_t* cand_count = (uint32_t*)((char*)a->ctl + offsetof(SpkStepCtl, cand_count));
  for (uint32_t m = 0; m < kRows; m++) {
    cp.approx[m] = op.approx[m] = ar[m];
    cp.maxima[m] = sc->maxima[m];
    cp.count[m] = &sc->count[m];
    op.count[m] = &sc->count[m];
    cp.keys[m] = sc->keys[m];
    op.keys[m] = sc->keys[m];
    cp.thr[m] = &sc->thr[m];
    op.thr[m] = &sc->thr[m];
    op.ids[m] = m < rows ? a->cand_ids + (uint64_t)m * cap : nullptr;
    op.cand_count[m] = cand_count + m;
    rp.x[m] = xr[m];
    rp.count[m] = cand_count + m;
    rp.ids[m] = op.ids[m];
    rp.logits[m] = m < rows ? a->cand_logits + (uint64_t)m * cap : nullptr;
  }
  cp.ctl = a->ctl;
  cp.margin = a->margin;
  cp.v = v;
  cp.blocks = blocks;
  cp.min_rank = a->min_rank;
  spk_launch(rt, k_head_collect, dim3(kCollectBlocks, rows), 1024, 0, cp);
  SPK_TRY(spk_launched(rt, "K13 collect"));
  op.ctl = a->ctl;
  op.v = v;
  op.cap = cap;
  op.min_rank = a->min_rank;
  spk_launch(rt, k_head_order, rows, kOrderThreads, 0, op);
  SPK_TRY(spk_launched(rt, "K13 order"));

  rp.head = (const uint8_t*)a->head.dev;
  rp.stride = stride;
  rp.d = d;
  rp.groups = groups32;
  rp.fault = a->ctl;
  return launch_rescore(rt, rp, rows, tiles, cap, "K13 rescore_u4", "K13 rescore_mma");
}

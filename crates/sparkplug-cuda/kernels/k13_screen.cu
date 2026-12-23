/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): the lookup of 2-bit codes.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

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
 * The rows of a call are those of one step program: 1 + K (at most 8), or as many for each of up
 * to SPK_MAX_ENTRIES entries (SpkHeadArgs::entry_rows), whose counts and flags go to the entry's
 * own control block. The codes are streamed once for all of them, and a row's result does not
 * depend on the others.
 *
 * Launches, nothing read back by the host:
 *
 *   k_head_screen<R>  <<<⌈tiles/60⌉, 480>>>  up to four rows. A thread per (tile, row pair j,
 *                     j + 8): both rows' codes are the same two 16-byte words per 64 columns
 *                     (layouts::q2_pos), so a warp reads four tiles' 256 bytes whole. The parameters
 *                     are read a line at a time too, two groups of a tile, and handed round
 *                     (`turn_params`). Two codes of a row at a time through its 4-entry FP16 table
 *                     (`__byte_perm`, as K06's w25_pair). Writes approx and the block's maximum per
 *                     activation row.
 *   k_head_screen_rows<RB, T, W>  <<<48, 32·W>>>  up to RB rows, the same sums in the same order.
 *                     What bounds it is no longer the stream of codes but the FP32 units and the
 *                     loads of x from shared memory; a load of four rows' x serves the 2·T head
 *                     rows of a thread, so T = 2 halves those. W is what an SM's registers hold
 *                     without a spill: 12 warps, 8 above 16 rows. Up to 8 rows there are registers left
 *                     for parameters by the line.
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
 * Rows are found by a base and a byte stride (common.cuh, row_at).
 */
#include "head_rescore.cuh"

#ifndef SPK_L2HINT_K13
#define SPK_L2HINT_K13 (SPK_L2_HINTS ? 2 : 0) /* spk_ld_weight: the Q2 screen's code and parameter lines, where both are read whole (common.cuh) */
#endif
#define K13_LDW(ptr) spk_ld_weight<SPK_L2HINT_K13>(ptr, l2_policy)

namespace {

constexpr uint32_t kScreenThreads = 480;
constexpr uint32_t kScreenTiles = kScreenThreads / 8u; /* a thread per (tile, row pair) */
constexpr uint32_t kMaxRows = SPK_STEP_ROWS;
static_assert(kMaxRows <= 32, "largest head screen tile");
constexpr uint32_t kEntryRows = sizeof(SpkStepCtl::cand_count) / sizeof(uint32_t); /* rows of a window: a count each */
constexpr uint32_t kMaxBlocks = SPK_SCREEN_MAX_BLOCKS;
constexpr uint32_t kTMax = SPK_SCREEN_TMAX;
constexpr uint32_t kCollectBlocks = 16;
constexpr uint32_t kOrderThreads = 1024;

/* rt->screen_scratch: what the launches of one call pass each other. */
struct Scratch {
  float maxima[kMaxRows][kMaxBlocks];
  uint32_t count[kMaxRows];
  float thr[kMaxRows];
  unsigned long long keys[kMaxRows][kTMax];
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
  const uint16_t* x;       /* row m at m · x_stride */
  float* approx;           /* V floats per row */
  float* maxima;           /* one per row and part of the head */
  uint32_t* count;         /* zeroed here for k_head_collect */
  SpkStepCtl* ctl;         /* every entry's SCREEN_OVERFLOW cleared here */
  uint64_t x_stride, approx_stride, maxima_stride, ctl_stride;
  uint32_t tiles, groups, d, rows, entries;
  uint32_t units, rounds, win; /* k_head_screen_rows */
};

/* What every row's chain of launches starts from. */
__device__ __forceinline__ void open_call(const HScreenP& p, uint32_t tid) {
  if (tid < p.rows) p.count[tid] = 0u;
  if (tid < p.entries) atomicAnd(&row_at(p.ctl, p.ctl_stride, tid)->flags_out, ~(uint32_t)SPK_CTL_SCREEN_OVERFLOW);
}

/* fp16(q · step + offset) as q2_decode computes it: an f32 product, an f32 sum, one rounding. */
__device__ __forceinline__ uint32_t q2_half(float q, float step, float off) { return (uint32_t)f32_to_f16(__fadd_rn(__fmul_rn(q, step), off)); }

/* A row's codes 0 … 3 as FP16 in the eight bytes {lo, hi}: code q is bytes 2q, 2q + 1. */
__device__ __forceinline__ void q2_table(uint32_t param, uint32_t& lo, uint32_t& hi) {
  const float step = f16_to_f32((uint16_t)(param & 0xFFFFu)), off = f16_to_f32((uint16_t)(param >> 16));
  lo = q2_half(0.0f, step, off) | (q2_half(1.0f, step, off) << 16);
  hi = q2_half(2.0f, step, off) | (q2_half(3.0f, step, off) << 16);
}

/* A line of a tile's parameters holds two groups of 64 columns, word 16 · (g mod 2) + r for tile row r, and the
 * tile's eight lanes load four words each. Lane j wants those of its rows, j and j + 8, in both groups: words
 * j + 8 · i, i = 0 … 3, which are component j mod 4 of lanes 2 · i + j / 4. */
__device__ __forceinline__ void turn_params(uint32_t out[4], const uint4& line, uint32_t lane) {
  const uint32_t j = lane & 7u, c = j & 3u;
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) {
    const uint32_t from = (lane & ~7u) + 2u * i + (j >> 2);
    const uint32_t x = __shfl_sync(0xFFFFFFFFu, line.x, from), y = __shfl_sync(0xFFFFFFFFu, line.y, from);
    const uint32_t z = __shfl_sync(0xFFFFFFFFu, line.z, from), w = __shfl_sync(0xFFFFFFFFu, line.w, from);
    out[i] = c == 0u ? x : c == 1u ? y : c == 2u ? z : w;
  }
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
  const uint4* pw = (const uint4*)(p.params + (uint64_t)tile * p.groups * 16u) + j;
  /* The second half of a line of parameters, lanes 4 … 7, is the next group's: with an odd number of
   * groups a tile's last line has none, and behind the last tile that is past the tensor. A thread
   * loads its words of the line at group g where g < par_end. */
  const uint32_t par_end = live && (j >> 2) < p.groups ? p.groups - (j >> 2) : 0u;
  /* The first weights before the wait for x: no kernel writes them. */
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K13>();
  uint4 n0 = make_uint4(0u, 0u, 0u, 0u), n1 = n0, np = n0;
  if (live) {
    n0 = spk_ld_weight_early<SPK_L2HINT_K13>(cw, l2_policy);
    n1 = spk_ld_weight_early<SPK_L2HINT_K13>(cw + 8, l2_policy);
    if (par_end > 0u) np = spk_ld_weight_early<SPK_L2HINT_K13>(pw, l2_policy);
  }
  spk_pdl_wait();
  if (blockIdx.x == 0u) open_call(p, tid);
#pragma unroll
  for (uint32_t m = 0; m < RP; m++) {
    const uint16_t* xm = row_at(p.x, p.x_stride, m < (uint32_t)R ? m : 0u);
    for (uint32_t c = tid; c < p.d; c += kScreenThreads) xs[c * RP + m] = m < (uint32_t)R ? bf16_to_f32(xm[c]) : 0.0f;
  }
  __syncthreads();
  spk_pdl_trigger();

  float a0[R], a1[R];
#pragma unroll
  for (int m = 0; m < R; m++) a0[m] = a1[m] = -0.0f; /* the neutral element of Rust's f32 Sum */
  uint32_t par[4] = {0u, 0u, 0u, 0u};
  /* A warp with any of its tiles in the head walks it whole: its lanes hand each other parameters. */
  if (tile - (lane >> 3) < p.tiles) {
    for (uint32_t g = 0; g < p.groups; g++) {
      const uint4 c0 = n0, c1 = n1;
      if ((g & 1u) == 0u) {
        turn_params(par, np, lane);
        if (g + 2u < par_end) np = K13_LDW(pw + (g + 2u) * 4u);
      }
      if (live && g + 1u < p.groups) {
        n0 = K13_LDW(cw + (g + 1u) * 16u);
        n1 = K13_LDW(cw + (g + 1u) * 16u + 8u);
      }
      uint32_t lo0, hi0, lo1, hi1;
      q2_table((g & 1u) ? par[2] : par[0], lo0, hi0);
      q2_table((g & 1u) ? par[3] : par[1], lo1, hi1);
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
    for (int m = 0; m < R && live; m++) {
      float* am = row_at(p.approx, p.approx_stride, (uint32_t)m);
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
    row_at(p.maxima, p.maxima_stride, tid)[blockIdx.x] = b;
  }
}

constexpr uint32_t kRowsBlocks = 48;       /* k_head_screen_rows: one block per SM */
constexpr uint32_t kRowsSmem = 101376;     /* what the device allows a block */

/* The sums of `k_head_screen` for up to RB rows. A warp works on 4 · T tiles: thread (i, j) on rows j
 * and j + 8 of tiles i, i + 4, …. The head is cut into units of one warp's tiles; a block owns its
 * share of them and takes them W at a time, `rounds` rounds.
 *
 * x does not fit beside itself: RB rows of 3,072 FP32 values are up to three blocks' shared memory.
 * It is staged a window of columns at a time, between two barriers, while the sums stay in
 * registers.
 *
 * Shared memory: xs[win][RB] | wmax[W][RB]. */
template <int RB, int T, int W>
__global__ void __launch_bounds__(W * 32, 1) k_head_screen_rows(HScreenP p) {
  extern __shared__ float xs[];
  constexpr uint32_t kPer = 4u * (uint32_t)T; /* tiles of a unit */
  constexpr bool kLines = RB <= 8;            /* parameters by the line; with more rows the sums need the registers */
  constexpr int kHint = kLines ? SPK_L2HINT_K13 : 0;
  const uint64_t l2_policy = spk_l2_policy<kHint>();
  float* wmax = xs + p.win * (uint32_t)RB;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, j = lane & 7u, nthreads = blockDim.x;
  const uint32_t u0 = (uint32_t)((uint64_t)blockIdx.x * p.units / gridDim.x), u1 = (uint32_t)((uint64_t)(blockIdx.x + 1u) * p.units / gridDim.x);
  const uint32_t halves = p.groups * 2u, nw = (p.d + p.win - 1u) / p.win;

  /* A thread's tiles of round r, and the pointers to its words. A tile past the head's last one
   * reads the first tile and stores nothing. */
  uint32_t tile[T];
  bool live[T];
  const uint4* cw[T];
  const uint32_t* pw[T];       /* the tile's parameters */
  uint4 n1[T], n2[T], nl[T];   /* codes and (kLines) parameters in flight */
  uint32_t np[T][2], par[T][4];
  auto request = [&](const uint4* at, bool early) { return early ? spk_ld_weight_early<kHint>(at, l2_policy) : spk_ld_weight<kHint>(at, l2_policy); };
  auto request_half = [&](uint4* dst, uint32_t h, bool early = false) {
#pragma unroll
    for (int t = 0; t < T; t++) dst[t] = request(cw[t] + (uint64_t)h * 8u, early);
  };
  /* Group g's parameters; by the line, those of g (even) and, if the head has it, g + 1. */
  auto request_params = [&](uint32_t g, bool early = false) {
#pragma unroll
    for (int t = 0; t < T; t++) {
      if constexpr (kLines) {
        if (g + (j >> 2) < p.groups) nl[t] = request((const uint4*)(pw[t] + (uint64_t)g * 16u) + j, early);
      } else {
        np[t][0] = __ldg(pw[t] + (uint64_t)g * 16u + j);
        np[t][1] = __ldg(pw[t] + (uint64_t)g * 16u + j + 8u);
      }
    }
  };
  auto open_round = [&](uint32_t r, bool early = false) {
    const uint32_t u = u0 + r * (uint32_t)W + warp;
#pragma unroll
    for (int t = 0; t < T; t++) {
      tile[t] = u * kPer + (lane >> 3) + 4u * (uint32_t)t;
      live[t] = u < u1 && tile[t] < p.tiles;
      const uint64_t at = (uint64_t)(live[t] ? tile[t] : 0u) * p.groups * 16u;
      cw[t] = p.codes + at + j;
      pw[t] = p.params + at;
    }
    if (u < u1) {
      request_half(n1, 0u, early);
      request_half(n2, 1u, early);
      request_params(0u, early);
    }
    return u < u1;
  };
  bool busy = open_round(0u, true);
  spk_pdl_wait();
  if (blockIdx.x == 0u) open_call(p, tid);
  for (uint32_t i = tid; i < p.win * (uint32_t)RB; i += nthreads) {
    if (i % (uint32_t)RB >= p.rows) xs[i] = 0.0f;
  }

  /* Columns [c0, c0 + n) of every row: a warp reads whole lines, four loads per thread in flight. */
  auto stage = [&](uint32_t c0, uint32_t n) {
    const uint32_t items = p.rows * (n / 2u);
    for (uint32_t base = tid; base < items; base += 4u * nthreads) {
      uint32_t v[4];
#pragma unroll
      for (uint32_t a = 0; a < 4u; a++) {
        const uint32_t i = base + a * nthreads, m = i / (n / 2u);
        if (i < items) v[a] = ((const uint32_t*)(row_at(p.x, p.x_stride, m) + c0))[i - m * (n / 2u)];
      }
#pragma unroll
      for (uint32_t a = 0; a < 4u; a++) {
        const uint32_t i = base + a * nthreads, m = i / (n / 2u), c = 2u * (i - m * (n / 2u));
        if (i < items) {
          xs[c * (uint32_t)RB + m] = __uint_as_float(v[a] << 16);
          xs[(c + 1u) * (uint32_t)RB + m] = __uint_as_float(v[a] & 0xFFFF0000u);
        }
      }
    }
  };

  for (uint32_t r = 0; r < p.rounds; r++) {
    float acc[2 * T][RB];
#pragma unroll
    for (int i = 0; i < 2 * T; i++) {
#pragma unroll
      for (int m = 0; m < RB; m++) acc[i][m] = -0.0f; /* the neutral element of Rust's f32 Sum */
    }
    uint32_t lo[2 * T], hi[2 * T];
    for (uint32_t w = 0; w < nw; w++) {
      const uint32_t c0 = w * p.win, c1 = min(c0 + p.win, p.d);
      if (r == 0u || nw > 1u) {
        /* A window replaces the one every warp has finished with. */
        if (r + w > 0u) __syncthreads();
        stage(c0, c1 - c0);
        __syncthreads();
        if (r == 0u && w == 0u) spk_pdl_trigger();
      }
      if (!busy) continue;
      const float* xc = xs;
      for (uint32_t h = c0 / 32u; h < c1 / 32u; h++) {
        uint4 c[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
          c[t] = n1[t];
          n1[t] = n2[t];
        }
        if (h + 2u < halves) request_half(n2, h + 2u);
        if ((h & 1u) == 0u) {
          const bool odd = (h & 2u) != 0u;
#pragma unroll
          for (int t = 0; t < T; t++) {
            if (kLines && !odd) turn_params(par[t], nl[t], lane);
            q2_table(!kLines ? np[t][0] : odd ? par[t][2] : par[t][0], lo[2 * t], hi[2 * t]);
            q2_table(!kLines ? np[t][1] : odd ? par[t][3] : par[t][1], lo[2 * t + 1], hi[2 * t + 1]);
          }
          if (kLines ? !odd && h + 4u < halves : h + 2u < halves) request_params(h / 2u + (kLines ? 2u : 1u));
        }
        for (uint32_t s = 0; s < 32u; s += 16u) {
          /* 16 columns: e and e + 8 (e < 8) are the codes at bits b and b + 8 of word e/2,
           * b = 2(e mod 2) + s (+4 for row j + 8). */
          uint32_t hv[2 * T][8];
#pragma unroll
          for (int t = 0; t < T; t++) {
            const uint32_t q[4] = {c[t].x >> s, c[t].y >> s, c[t].z >> s, c[t].w >> s};
#pragma unroll
            for (uint32_t e = 0; e < 8u; e++) {
              const uint32_t v = q[e >> 1] >> (2u * (e & 1u));
              hv[2 * t][e] = __byte_perm(lo[2 * t], hi[2 * t], (v & 0x0303u) * 0x22u + 0x1010u);
              hv[2 * t + 1][e] = __byte_perm(lo[2 * t + 1], hi[2 * t + 1], ((v >> 4) & 0x0303u) * 0x22u + 0x1010u);
            }
          }
#pragma unroll
          for (uint32_t cc = 0; cc < 16u; cc++) {
            float wv[2 * T];
#pragma unroll
            for (int i = 0; i < 2 * T; i++) wv[i] = cc < 8u ? half_lo(hv[i][cc & 7u]) : half_hi(hv[i][cc & 7u]);
#pragma unroll
            for (int m = 0; m < RB; m += 4) {
              const float4 xv = *(const float4*)(xc + cc * (uint32_t)RB + (uint32_t)m);
#pragma unroll
              for (int i = 0; i < 2 * T; i++) {
                acc[i][m] = fmaf(wv[i], xv.x, acc[i][m]);
                acc[i][m + 1] = fmaf(wv[i], xv.y, acc[i][m + 1]);
                acc[i][m + 2] = fmaf(wv[i], xv.z, acc[i][m + 2]);
                acc[i][m + 3] = fmaf(wv[i], xv.w, acc[i][m + 3]);
              }
            }
          }
          xc += 16u * (uint32_t)RB;
        }
      }
    }
    /* The round's logits, and its maximum per activation row; NaN is never a maximum (fmaxf). */
#pragma unroll
    for (int m = 0; m < RB; m++) {
      float mv = -INFINITY;
      if ((uint32_t)m < p.rows) {
        float* am = row_at(p.approx, p.approx_stride, (uint32_t)m);
#pragma unroll
        for (int t = 0; t < T; t++) {
          if (live[t]) {
            am[tile[t] * 16u + j] = acc[2 * t][m];
            am[tile[t] * 16u + j + 8u] = acc[2 * t + 1][m];
            mv = fmaxf(mv, fmaxf(acc[2 * t][m], acc[2 * t + 1][m]));
          }
        }
        for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
        if (lane == 0) wmax[warp * (uint32_t)RB + (uint32_t)m] = mv;
      }
    }
    if (r + 1u < p.rounds) busy = open_round(r + 1u);
    __syncthreads();
    if (tid < p.rows) {
      float b = -INFINITY;
      for (uint32_t w = 0; w < (uint32_t)W; w++) b = fmaxf(b, wmax[w * (uint32_t)RB + tid]);
      row_at(p.maxima, p.maxima_stride, tid)[blockIdx.x * p.rounds + r] = b;
    }
    __syncthreads();
  }
}

/* ---- k_head_collect ----------------------------------------------------------------------------- */

struct CollectP {
  const float* approx;
  const float* maxima;
  uint32_t* count;
  unsigned long long* keys; /* kTMax per row */
  float* thr;              /* best − margin, for k_head_order */
  SpkStepCtl* ctl;         /* NUMERIC_FAULT on a NaN approximate logit */
  uint64_t approx_stride, maxima_stride, keys_stride, ctl_stride;
  float margin;
  uint32_t v, blocks, min_rank; /* blocks: the parts of the head with a maximum each */
  uint32_t entry_rows;
};

__global__ void __launch_bounds__(1024) k_head_collect(CollectP p) {
  spk_pdl_entry();
  __shared__ float mx[kMaxBlocks];
  __shared__ float s_best, s_kth;
  const uint32_t m = blockIdx.y, tid = threadIdx.x, lane = tid & 31u;
  const float* maxima = row_at(p.maxima, p.maxima_stride, m);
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
  if (blockIdx.x == 0u && tid == 0u) *row_at(p.thr, sizeof(float), m) = thr;

  const float* a = row_at(p.approx, p.approx_stride, m);
  uint32_t* count = row_at(p.count, sizeof(uint32_t), m);
  unsigned long long* keys = row_at(p.keys, p.keys_stride, m);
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
  if (nan) atomicOr(&row_at(p.ctl, p.ctl_stride, m / p.entry_rows)->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
}

/* ---- k_head_order ------------------------------------------------------------------------------- */

struct OrderP {
  const float* approx;
  const uint32_t* count;
  const unsigned long long* keys;
  const float* thr;
  uint32_t* ids;           /* cand_ids, `cap` per row */
  SpkStepCtl* ctl;         /* cand_count[m mod entry_rows] of entry m / entry_rows, SCREEN_OVERFLOW */
  uint64_t approx_stride, keys_stride, ids_stride, ctl_stride;
  uint32_t v, cap, min_rank;
  uint32_t entry_rows;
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
  const uint32_t total = *row_at(p.count, sizeof(uint32_t), m);
  const uint32_t kthr = order_key(*row_at(p.thr, sizeof(float), m));
  uint32_t n, n_s;
  if (total <= kTMax) {
    /* Every candidate is among the `total` rows >= lo, and the candidates are a prefix of them
     * in rank order: the first min_rank, and those >= best − margin. */
    const unsigned long long* keys = row_at(p.keys, p.keys_stride, m);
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
    const float* a = row_at(p.approx, p.approx_stride, m);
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
  uint32_t* ids = row_at(p.ids, p.ids_stride, m);
  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];
  if (tid == 0) {
    const uint32_t e = m / p.entry_rows;
    SpkStepCtl* ctl = row_at(p.ctl, p.ctl_stride, e);
    ctl->cand_count[m - e * p.entry_rows] = n;
    if (n_s > p.cap) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_SCREEN_OVERFLOW);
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

/* Sets p.units, p.rounds and p.win; `parts`: the maxima per row the kernel leaves. */
template <int RB, int T, int W>
SpkStatus launch_head_screen_rows(SpkRt* rt, HScreenP p, uint32_t& parts) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_head_screen_rows<RB, T, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kRowsSmem));
    allowed = true;
  }
  constexpr uint32_t row = (uint32_t)RB * 4u, most = (kRowsSmem - (uint32_t)W * row) / row / 64u * 64u;
  const uint32_t nw = (p.d + most - 1u) / most;
  p.win = (uint32_t)spk_up((p.d + nw - 1u) / nw, 64);
  p.units = (p.tiles + 4u * (uint32_t)T - 1u) / (4u * (uint32_t)T);
  const uint32_t blocks = p.units < kRowsBlocks ? p.units : kRowsBlocks;
  p.rounds = ((p.units + blocks - 1u) / blocks + (uint32_t)W - 1u) / (uint32_t)W;
  parts = blocks * p.rounds;
  SPK_REQUIRE(rt, parts <= kMaxBlocks && (p.win + W) * row <= kRowsSmem, "K13 screen: tile exceeds scratch or shared memory");
  spk_launch(rt, k_head_screen_rows<RB, T, W>, blocks, (uint32_t)W * 32u, (p.win + (uint32_t)W) * row, p);
  return spk_launched(rt, "K13 screen rows");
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
  const uint32_t entry_rows = a->entry_rows ? a->entry_rows : rows;
  SPK_REQUIRE(rt, rows >= 1 && rows <= kMaxRows && entry_rows <= kEntryRows && rows % entry_rows == 0 && rows / entry_rows <= SPK_MAX_ENTRIES && a->row_sel == SPK_ROWS_ALL,
              "K13 screen: %u rows, %u per entry (up to %u, %u per entry)", rows, a->entry_rows, kMaxRows, kEntryRows);
  SPK_REQUIRE(rt, a->x && a->ctl, "K13 screen: needs x and the step control block");
  if (!a->approx) return spk_fail(rt, SPK_E_UNSUPPORTED, "K13 screen: the device screen needs the approx scratch");
  if (rescore) {
    SPK_REQUIRE(rt, cap >= 1 && cap <= SPK_M2_SCREEN_CAP && a->cand_ids && a->cand_logits, "K13 screen: cap %u (1..=%u) and the candidate buffers", cap,
                (uint32_t)SPK_M2_SCREEN_CAP);
    SPK_REQUIRE(rt, a->margin >= 0.0f && isfinite(a->margin), "K13 screen: margin %g", (double)a->margin);
  }
  if (!aligned(a->head.dev, 16) || !aligned(a->q2_codes.dev, 16) || !aligned(a->q2_params.dev, 16) || !aligned(a->x, 4) || !aligned(a->approx, 4) ||
      !aligned(a->cand_ids, 4) || !aligned(a->cand_logits, 4))
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K13 screen: the head and the Q2 tensors must be 16-byte aligned, every other buffer 4-byte aligned");

  Scratch* sc = (Scratch*)rt->screen_scratch;
  HScreenP sp = {};
  sp.codes = (const uint4*)a->q2_codes.dev;
  sp.params = (const uint32_t*)a->q2_params.dev;
  sp.x = (const uint16_t*)a->x;
  sp.approx = (float*)a->approx;
  sp.maxima = sc->maxima[0];
  sp.count = sc->count;
  sp.ctl = a->ctl;
  sp.x_stride = (uint64_t)d * 2u;
  sp.approx_stride = (uint64_t)v * 4u;
  sp.maxima_stride = sizeof sc->maxima[0];
  sp.ctl_stride = sizeof(SpkStepCtl);
  sp.tiles = tiles;
  sp.groups = groups64;
  sp.d = d;
  sp.rows = rows;
  sp.entries = rows / entry_rows;
  uint32_t parts = blocks;
  if (rows <= kRows) {
    switch (rows) {
      case 1: SPK_TRY(launch_head_screen<1>(rt, sp, blocks)); break;
      case 2: SPK_TRY(launch_head_screen<2>(rt, sp, blocks)); break;
      case 3: SPK_TRY(launch_head_screen<3>(rt, sp, blocks)); break;
      default: SPK_TRY(launch_head_screen<4>(rt, sp, blocks)); break;
    }
  } else if (rows <= 8u) {
    SPK_TRY((launch_head_screen_rows<8, 2, 12>(rt, sp, parts)));
  } else if (rows <= 12u) {
    SPK_TRY((launch_head_screen_rows<12, 2, 12>(rt, sp, parts)));
  } else if (rows <= 16u) {
    SPK_TRY((launch_head_screen_rows<16, 2, 12>(rt, sp, parts)));
  } else if (rows <= 24u) {
    SPK_TRY((launch_head_screen_rows<24, 2, 8>(rt, sp, parts)));
  } else {
    /* Eight warps keep 128 sums per thread in registers and still cover 64 tiles
     * per block. At D = 3072 the block stages (768 + 8) * 32 * 4 bytes. */
    SPK_TRY((launch_head_screen_rows<32, 2, 8>(rt, sp, parts)));
  }
  if (!rescore) return SPK_OK;

  CollectP cp = {};
  cp.approx = sp.approx;
  cp.maxima = sp.maxima;
  cp.count = sp.count;
  cp.keys = sc->keys[0];
  cp.thr = sc->thr;
  cp.ctl = a->ctl;
  cp.approx_stride = sp.approx_stride;
  cp.maxima_stride = sp.maxima_stride;
  cp.keys_stride = sizeof sc->keys[0];
  cp.ctl_stride = sizeof(SpkStepCtl);
  cp.margin = a->margin;
  cp.v = v;
  cp.blocks = parts;
  cp.min_rank = a->min_rank;
  cp.entry_rows = entry_rows;
  spk_launch(rt, k_head_collect, dim3(kCollectBlocks, rows), 1024, 0, cp);
  SPK_TRY(spk_launched(rt, "K13 collect"));

  OrderP op = {};
  op.approx = sp.approx;
  op.count = sp.count;
  op.keys = cp.keys;
  op.thr = cp.thr;
  op.ids = a->cand_ids;
  op.ctl = a->ctl;
  op.approx_stride = sp.approx_stride;
  op.keys_stride = cp.keys_stride;
  op.ids_stride = (uint64_t)cap * 4u;
  op.ctl_stride = sizeof(SpkStepCtl);
  op.v = v;
  op.cap = cap;
  op.min_rank = a->min_rank;
  op.entry_rows = entry_rows;
  spk_launch(rt, k_head_order, rows, kOrderThreads, 0, op);
  SPK_TRY(spk_launched(rt, "K13 order"));

  RescoreP rp = {};
  rp.head = (const uint8_t*)a->head.dev;
  rp.stride = stride;
  rp.x = sp.x;
  rp.count = (const uint32_t*)((const char*)a->ctl + offsetof(SpkStepCtl, cand_count));
  rp.ids = a->cand_ids;
  rp.logits = a->cand_logits;
  rp.fault = a->ctl;
  rp.x_stride = sp.x_stride;
  rp.count_stride = sizeof(SpkStepCtl);
  rp.cand_stride = op.ids_stride;
  rp.fault_stride = sizeof(SpkStepCtl);
  rp.entry_rows = entry_rows;
  rp.d = d;
  rp.groups = groups32;
  return launch_rescore(rt, rp, rows, tiles, cap, "K13 rescore_u4", "K13 rescore_mma");
}

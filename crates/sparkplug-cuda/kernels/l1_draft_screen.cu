/* l1_draft_screen.cu — lever L1, `spk_m2_draft_head_screen` (sparkplug_m2.h; ROADMAP.md §5 item 7).
 *
 * The draft head (INT4G32_T16 [V, D], 79.6 MB for NemoChonk-Nano) read through its 2-bit copy
 * (Q2G64_CODES / Q2G64_PARAMS, WEIGHT_FORMAT.md §6.7, 43 MB): approximate logits of every row, the
 * candidates within a shrinking margin of the best, their exact INT4 logits, and the argmax of
 * those. The CPU definition is src/levers/l1_draft_screen.rs (`screen`, `select`); tests/m2_l1.rs
 * holds this file to it and to the device full head.
 *
 * Four launches, nothing read back by the host (CUDA_KERNELS.md §1.2):
 *
 *   k_q2_screen<R>  <<<64, 16 · ⌈tiles/64⌉>>>   block b owns tiles [b·T/64, (b+1)·T/64), one
 *                   thread per head row. The thread streams its row's codes (two 16-byte words
 *                   per 64 columns; the 8 lanes of a tile half share them, so a warp reads whole
 *                   lines) and sums code-value × activation in column order for the R activation
 *                   rows, staged in shared memory as FP32 [D][1|2|4]. Stores approx[] and the
 *                   block's maximum per activation row in the 64 floats after the row's logits.
 *   k_q2_select     <<<rows, 1024>>>   best = max of the 64 maxima; a warp per contiguous
 *                   32nd of the row counts the rows passing each of the six thresholds, the first
 *                   level with at most `cap` is kept, and a second pass writes the passing ids in
 *                   increasing order (ballot + popc, warp offsets from a scan of the counts), then
 *                   the SPK_NO_DRAFT terminator. The count n goes into the first float of the
 *                   maxima scratch (already consumed), where the next two launches read it.
 *   k_rescore_u4 / k_rescore_mma   <<<(min(cap, 128), rows), 32 · max(4, KS)>>>   a block per
 *                   candidate (grid-stride over the n candidates), the exact logit by the
 *                   arithmetic of the device full head (below).
 *   k_pick          <<<rows, 128>>>   argmax of the n exact logits (argmax.cuh: largest, ties to
 *                   the lower id, a NaN in first place stays), through the shortlist;
 *                   NUMERIC_FAULT on a non-finite exact logit or n = 0 (pick SPK_NO_DRAFT).
 *
 * Numerics.
 *
 * Approximate logits are bit-identical to the CPU rule (`screen`): a weight is
 * fp16(code · step + offset) computed as f32 multiply then add (__fmul_rn, __fadd_rn), the
 * activation is fp16(bf16 x), and the sum runs over columns 0 … D−1 from −0.0 (Rust's f32 `Sum`).
 * Each product of two FP16 values is exact in FP32, so fmaf(w, x, acc) is the CPU's `acc + w · x`
 * to the bit. The candidate lists therefore equal the CPU's exactly.
 *
 * Exact logits are bit-identical to the device full head (K13 → spk_linear_launch, F32 epilogue,
 * k03_linear.cu) on the same call (the same `rows`), as CUDA_KERNELS.md §6.1 requires of K13's
 * rescore. K03 takes one of two paths and this file reproduces whichever it would take:
 *
 *   rows ≤ 4 and (D/32) % 16 = 0 → k_linear_u4, or for a window of 2 … 4 rows k_linear_u4_rows,
 *       which gives every row the one-row kernel's bits. The fixed point is per 32-column group: its
 *       digits (fixed_digits, copied) and its two exponent factors fa, fb come from the largest
 *       exponent of the group's own activations. Per group the integer Σ (code − zp) · pair_t(x)
 *       over the eight base-16 digits is an exact integer whatever the order, so it is computed
 *       with scalar IMADs; what is FP32 is replicated operation for operation: per (column range
 *       k, digit pair t) the chain tl = fmaf(scale_g · fa_g, (float)il · (fb_g · 2^(8t)), tl)
 *       over the range's groups in order, the pair sums (t0 + t1) + (t2 + t3), and the ranges
 *       summed from 0.0 in order. KS is launch_u4's (largest of 12, 8, 6, 4, 3, 2 with
 *       4 · KS ≤ D/32 and tiles · KS ≤ 2,304), range k being groups [k·G/KS, (k+1)·G/KS).
 *   otherwise → k_linear_decode<INT4>. The FP16 tensor-core product is not reproducible in scalar
 *       code, so the candidate's tile goes through the same mma.m16n8k16 sequence with the same
 *       A fragments (load_a, LUT copied), the activation row in the same B column (m mod the
 *       rows per K03 pass) and the same per-group update. K03's `tot += s · (c − z · sx)` is
 *       compiled by ptxas 13.0 as FFMA(z, −sx, c) then FFMA(s, ·, tot) (checked in its SASS);
 *       it is written here as fmaf(s, fmaf(−z, sx, c), tot). KS is plan_ksplit's for hint 0 (K13
 *       passes none), reduced as launch_tiles reduces it.
 *
 * This is a copy of K03's arithmetic, not a call into it: a change of K03's order, its K-split
 * plan or ptxas's contraction of that line must be mirrored here. tests/m2_l1.rs compares the
 * candidate logits with the device full head bit for bit on both paths to catch exactly that.
 * Against the CPU oracle (`exact_logit`, FP32 in column order on BF16 activations) the exact
 * logits differ as K13's full head does: rel ≤ 2e-3 (CUDA_KERNELS.md §6.1), in practice ~1e-6.
 *
 * Contract violations are SPK_E_INVALID, as the CPU definition rejects them. SPK_E_UNSUPPORTED:
 * tensors or buffers not aligned for the loads (head tiles and Q2 codes to 16 bytes, everything
 * else to 4).
 *
 * No global address is formed as `pointer parameter + parameter · scale` (common.cuh,
 * SpkGroupsView): every per-row base is resolved on the host and passed in a pointer array.
 */
#include "argmax.cuh"

#include "sparkplug_m2.h"

namespace {

constexpr uint32_t kRows = SPK_M2_SCREEN_ROWS;
constexpr uint32_t kBlocks = SPK_M2_SCREEN_BLOCKS;
constexpr uint32_t kLevels = SPK_M2_SCREEN_LEVELS;
constexpr uint32_t kSelectThreads = 1024;
constexpr uint32_t kPickThreads = 128;
constexpr uint32_t kRescoreGrid = 128;              /* blocks per activation row; candidates grid-stride */
constexpr uint32_t kMaxGroups = SPK_M2_SCREEN_MAX_D / 32u;
constexpr uint32_t kK03SmemLimit = 98304;           /* k03_linear.cu kSmemLimit */
constexpr uint32_t kU4Warps = 24, kU4Blocks = 96;   /* k03_linear.cu launch_u4 */
constexpr uint32_t kU4MaxRows = 4;                  /* k03_linear.cu: rows of a window on the 4-bit path */
constexpr uint32_t kU4MaxKs = 12;                   /* its largest column split */

static_assert(kBlocks == 64 && kLevels == 6, "the screen's block maxima and levels");

__device__ __forceinline__ float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

/* Element m of a per-row pointer array of the kernel parameters, by selection: an index that is
 * not a compile-time constant would make nvcc copy the whole parameter struct to local memory. */
template <class T>
__device__ __forceinline__ T row_of(const T (&arr)[kRows], uint32_t m) {
  static_assert(kRows == 4, "row_of selects among four rows");
  return m == 0u ? arr[0] : m == 1u ? arr[1] : m == 2u ? arr[2] : arr[3];
}

/* The rule's level j scales the margin by 2^-j, the last level by 0 (l1_draft_screen.rs `margins`). */
__device__ __forceinline__ float level_factor(uint32_t j) { return j + 1u < kLevels ? __uint_as_float((127u - j) << 23) : 0.0f; }

/* ---- k_q2_screen ---------------------------------------------------------------------------- */

struct ScreenP {
  const uint4* codes;              /* Q2G64_CODES: per (tile, group of 64) 64 words = 16 uint4 */
  const uint32_t* params;          /* Q2G64_PARAMS: per (tile, group, row) FP16 step | FP16 offset << 16 */
  const uint16_t* x[kRows];        /* BF16 activation rows */
  float* approx[kRows];            /* row starts of the approx scratch */
  float* maxima[kRows];            /* approx[m] + V: the 64 block maxima */
  uint32_t tiles, groups, d;       /* groups = D / 64 */
};

/* fp16(q · step + offset), as q2_decode computes it: an f32 product, an f32 sum, one rounding. */
__device__ __forceinline__ float q2_value(float q, float step, float off) { return round_f16(__fadd_rn(__fmul_rn(q, step), off)); }

template <int R>
__global__ void __launch_bounds__(1024) k_q2_screen(ScreenP p) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : 4u;
  extern __shared__ float xs[]; /* [d][RP]: fp16(x) as f32, padded rows zero */
  __shared__ float wmax[32][R];
  const uint32_t tid = threadIdx.x, nthreads = blockDim.x, warp = tid >> 5, lane = tid & 31u;
#pragma unroll
  for (uint32_t m = 0; m < RP; m++) {
    for (uint32_t c = tid; c < p.d; c += nthreads) xs[c * RP + m] = m < (uint32_t)R ? round_f16(bf16_to_f32(p.x[m][c])) : 0.0f;
  }
  __syncthreads();

  const uint32_t t0 = blockIdx.x * p.tiles / kBlocks, t1 = (blockIdx.x + 1u) * p.tiles / kBlocks;
  const uint32_t tile = t0 + (tid >> 4), r = tid & 15u;
  const bool live = tile < t1;
  float acc[R];
#pragma unroll
  for (int m = 0; m < R; m++) acc[m] = -0.0f; /* the neutral element of Rust's f32 Sum */
  if (live) {
    /* Row r's codes: words half·32 + 4(r mod 8) + q of each (tile, group), q = 0 … 3 — one uint4
     * per half; nibble pairs 2(r/8), 2(r/8)+1 of each byte are its slots (layouts::q2_pos). */
    const uint4* cw = p.codes + (uint64_t)tile * p.groups * 16u + (r & 7u);
    const uint32_t* pw = p.params + (uint64_t)tile * p.groups * 16u + r;
    const uint32_t sh = 4u * (r >> 3);
    uint4 n0 = __ldg(cw), n1 = __ldg(cw + 8);
    uint32_t np = __ldg(pw);
    for (uint32_t g = 0; g < p.groups; g++) {
      const uint4 c0 = n0, c1 = n1;
      const uint32_t pc = np;
      if (g + 1u < p.groups) {
        n0 = __ldg(cw + (g + 1u) * 16u);
        n1 = __ldg(cw + (g + 1u) * 16u + 8u);
        np = __ldg(pw + (g + 1u) * 16u);
      }
      const float step = f16_to_f32((uint16_t)(pc & 0xFFFFu)), off = f16_to_f32((uint16_t)(pc >> 16));
      const float v0 = q2_value(0.0f, step, off), v1 = q2_value(1.0f, step, off);
      const float v2 = q2_value(2.0f, step, off), v3 = q2_value(3.0f, step, off);
      const uint32_t w[8] = {c0.x >> sh, c0.y >> sh, c0.z >> sh, c0.w >> sh, c1.x >> sh, c1.y >> sh, c1.z >> sh, c1.w >> sh};
      const float* xg = xs + g * 64u * RP;
#pragma unroll
      for (uint32_t c = 0; c < 64u; c++) {
        /* Column c of the group: half c/32, word q = (c/2) mod 4, slot 4·((c/8) mod 2) + 2(r/8) + c mod 2,
         * second code of the slot when (c/16) mod 2. */
        const uint32_t q = (w[(c >> 5) * 4u + ((c >> 1) & 3u)] >> (8u * ((c >> 3) & 1u) + 2u * (c & 1u) + 16u * ((c >> 4) & 1u))) & 3u;
        const float wv = (q & 2u) ? ((q & 1u) ? v3 : v2) : ((q & 1u) ? v1 : v0);
        if constexpr (RP == 4u) {
          const float4 xv = *(const float4*)(xg + c * 4u);
          acc[0] = fmaf(wv, xv.x, acc[0]);
          acc[1] = fmaf(wv, xv.y, acc[1]);
          acc[2] = fmaf(wv, xv.z, acc[2]);
          if constexpr (R > 3) acc[R - 1] = fmaf(wv, xv.w, acc[R - 1]);
        } else if constexpr (RP == 2u) {
          const float2 xv = *(const float2*)(xg + c * 2u);
          acc[0] = fmaf(wv, xv.x, acc[0]);
          acc[R - 1] = fmaf(wv, xv.y, acc[R - 1]);
        } else {
          acc[0] = fmaf(wv, xg[c], acc[0]);
        }
      }
    }
    const uint32_t row = tile * 16u + r;
#pragma unroll
    for (int m = 0; m < R; m++) p.approx[m][row] = acc[m];
  }
  /* The block's maximum per activation row; NaN is never a maximum (fmaxf), as in `select`. */
#pragma unroll
  for (int m = 0; m < R; m++) {
    float mv = live ? acc[m] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
    if (lane == 0) wmax[warp][m] = mv;
  }
  __syncthreads();
  if (tid < (uint32_t)R) {
    float b = -INFINITY;
    for (uint32_t w = 0; w < (nthreads + 31u) / 32u; w++) b = fmaxf(b, wmax[w][tid]);
    row_of(p.maxima, tid)[blockIdx.x] = b;
  }
}

/* ---- k_q2_select ---------------------------------------------------------------------------- */

struct SelectP {
  const float* approx[kRows];
  float* maxima[kRows];            /* in: the 64 block maxima; out: [0] = the candidate count n (u32) */
  uint32_t* ids[kRows];            /* cand_ids row starts */
  float margin;
  uint32_t v, cap, chunk;          /* chunk: rows per warp, a multiple of 32 */
};

__global__ void __launch_bounds__(kSelectThreads) k_q2_select(SelectP p) {
  __shared__ uint32_t wcnt[32][kLevels];
  __shared__ uint32_t woff[32];
  __shared__ float s_best;
  __shared__ uint32_t s_level, s_n;
  const uint32_t m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const float* a = row_of(p.approx, m);
  float* maxima = row_of(p.maxima, m);
  if (warp == 0) {
    float b = -INFINITY;
    for (uint32_t i = lane; i < kBlocks; i += 32u) b = fmaxf(b, maxima[i]);
    for (int o = 16; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor_sync(0xFFFFFFFFu, b, o));
    if (lane == 0) s_best = b;
  }
  __syncthreads();
  const float best = s_best;
  float th[kLevels];
#pragma unroll
  for (uint32_t j = 0; j < kLevels; j++) th[j] = __fsub_rn(best, __fmul_rn(p.margin, level_factor(j)));

  const uint32_t lo = warp * p.chunk, hi = min(lo + p.chunk, p.v);
  uint32_t cnt[kLevels];
#pragma unroll
  for (uint32_t j = 0; j < kLevels; j++) cnt[j] = 0;
  for (uint32_t i = lo + lane; i < hi; i += 32u) {
    const float x = a[i];
#pragma unroll
    for (uint32_t j = 0; j < kLevels; j++) cnt[j] += (uint32_t)(x >= th[j]);
  }
#pragma unroll
  for (uint32_t j = 0; j < kLevels; j++) {
    for (int o = 16; o > 0; o >>= 1) cnt[j] += __shfl_xor_sync(0xFFFFFFFFu, cnt[j], o);
    if (lane == 0) wcnt[warp][j] = cnt[j];
  }
  __syncthreads();
  if (tid == 0) {
    /* The first level whose candidates fit, else the last (its cap lowest ids). */
    uint32_t level = kLevels - 1u, total = 0;
    for (uint32_t j = 0; j < kLevels; j++) {
      uint32_t t = 0;
      for (uint32_t w = 0; w < 32u; w++) t += wcnt[w][j];
      if (t <= p.cap || j + 1u == kLevels) {
        level = j;
        total = t;
        break;
      }
    }
    uint32_t run = 0;
    for (uint32_t w = 0; w < 32u; w++) {
      woff[w] = run;
      run += wcnt[w][level];
    }
    s_level = level;
    s_n = min(total, p.cap);
  }
  __syncthreads();
  const uint32_t level = s_level, n = s_n;
  const float t = __fsub_rn(best, __fmul_rn(p.margin, level_factor(level)));
  uint32_t* out = row_of(p.ids, m);
  uint32_t base = woff[warp];
  for (uint32_t i0 = lo; i0 < hi && base < n; i0 += 32u) {
    const uint32_t i = i0 + lane;
    const bool pass = i < hi && a[i] >= t;
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pass);
    const uint32_t pos = base + __popc(bal & ((1u << lane) - 1u));
    if (pass && pos < n) out[pos] = i;
    base += __popc(bal);
  }
  if (tid == 0) {
    if (n < p.cap) out[n] = SPK_NO_DRAFT;
    /* The maxima were read before the first barrier: their first float now carries n. */
    *(uint32_t*)maxima = n;
  }
}

/* ---- exact logits: the device full head's arithmetic ------------------------------------------ */

struct RescoreP {
  const uint8_t* head;             /* INT4G32_T16 tiles */
  uint64_t stride;                 /* bytes per tile */
  const uint16_t* x[kRows];
  const uint32_t* count[kRows];    /* (const uint32_t*)maxima[m]: n, from k_q2_select */
  const uint32_t* ids[kRows];
  float* logits[kRows];            /* cand_logits row starts */
  uint32_t d, groups;              /* groups = D / 32 */
  uint32_t ks;                     /* K03's column ranges per tile on its path */
  uint32_t per;                    /* k_rescore_mma: rows per K03 decode pass (B column = m mod per) */
};

/* k03_linear.cu `fixed_digits`, verbatim. */
__device__ __forceinline__ uint32_t fixed_digits(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  v = sh >= 31u ? 0u : (sh ? ((v >> (sh - 1u)) + 1u) >> 1 : v);
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

/* Digit j (−8 … 7) of a fixed_digits word. */
__device__ __forceinline__ int digit(uint32_t u, uint32_t j) { return (int)(u << (28u - 4u * j)) >> 28; }

/* k_linear_u4's numbers for one head row. Shared memory: the activation row as four signed digit
 * pairs per column (digit 2t + 16 · digit 2t+1, t = 0 … 3, as int16), per group its two exponent
 * factors, and per group the four integer dot products and the scale. */
__global__ void __launch_bounds__(32 * kU4MaxKs) k_rescore_u4(RescoreP p) {
  __shared__ short2 pd[SPK_M2_SCREEN_MAX_D][2];
  __shared__ float fe[kMaxGroups][2];
  __shared__ int il[4][kMaxGroups];
  __shared__ float sc[kMaxGroups];
  __shared__ float part[kU4MaxKs][4];
  const uint32_t m = blockIdx.y, tid = threadIdx.x, nthreads = blockDim.x;
  const uint32_t n = *row_of(p.count, m);
  if (blockIdx.x >= n) return;
  const uint16_t* x = row_of(p.x, m);
  const uint32_t* ids = row_of(p.ids, m);
  float* logits = row_of(p.logits, m);
  const uint32_t G = p.groups;

  /* Per 32-column group, as k_linear_u4 stages it: the largest exponent of the group's own
   * activations, their digits at that exponent, and the exponent in two factors. */
  for (uint32_t g = tid; g < G; g += nthreads) {
    const uint16_t* xg = x + g * 32u;
    uint32_t mx = 0;
    for (uint32_t c = 0; c < 32u; c++) mx = max(mx, (uint32_t)xg[c] & 0x7FFFu);
    const uint32_t emax = max(mx >> 7, 1u);
    for (uint32_t c = 0; c < 32u; c++) {
      const uint32_t u = fixed_digits(xg[c], emax);
      pd[g * 32u + c][0] = make_short2((short)(digit(u, 0) + 16 * digit(u, 1)), (short)(digit(u, 2) + 16 * digit(u, 3)));
      pd[g * 32u + c][1] = make_short2((short)(digit(u, 4) + 16 * digit(u, 5)), (short)(digit(u, 6) + 16 * digit(u, 7)));
    }
    const int ea = ((int)emax - 156) / 2, eb = ((int)emax - 156) - ea;
    fe[g][0] = (mx >> 7) == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float((uint32_t)(127 + ea) << 23);
    fe[g][1] = __uint_as_float((uint32_t)(127 + eb) << 23);
  }
  __syncthreads();

  for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
    const uint32_t id = ids[i];
    const uint8_t* tp = p.head + (uint64_t)(id >> 4) * p.stride;
    const uint32_t r = id & 15u, rl = r & 7u, rsh = 8u * (r >> 3);
    for (uint32_t g = tid; g < G; g += nthreads) {
      /* Row r's codes of group g: lanes 4(r mod 8) + q of k-steps 2g, 2g+1, bytes r/8 and 2 + r/8
       * (WEIGHT_FORMAT.md §6.3): after a shift by 8 · (r/8), nibbles 0, 1, 4, 5 of word q are
       * columns 2q, 2q+1, 8+2q, 9+2q of the k-step. */
      const uint4 s0 = __ldg((const uint4*)tp + (2u * g) * 8u + rl);
      const uint4 s1 = __ldg((const uint4*)tp + (2u * g + 1u) * 8u + rl);
      const int zp = (int)((__ldg((const unsigned long long*)(tp + (uint64_t)G * 288u) + g) >> (4u * r)) & 15ull);
      const uint32_t w[8] = {s0.x >> rsh, s0.y >> rsh, s0.z >> rsh, s0.w >> rsh, s1.x >> rsh, s1.y >> rsh, s1.z >> rsh, s1.w >> rsh};
      int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
#pragma unroll
      for (uint32_t k = 0; k < 8u; k++) {
        const uint32_t cbase = 32u * g + 16u * (k >> 2) + 2u * (k & 3u);
#pragma unroll
        for (uint32_t e = 0; e < 4u; e++) {
          const uint32_t nib = (e & 1u) + 4u * (e >> 1);     /* 0, 1, 4, 5 */
          const uint32_t col = cbase + (e & 1u) + 8u * (e >> 1);
          const int v = (int)((w[k] >> (4u * nib)) & 15u) - zp;
          const short2 lo = pd[col][0], hi = pd[col][1];
          i0 += v * (int)lo.x;
          i1 += v * (int)lo.y;
          i2 += v * (int)hi.x;
          i3 += v * (int)hi.y;
        }
      }
      il[0][g] = i0;
      il[1][g] = i1;
      il[2][g] = i2;
      il[3][g] = i3;
      sc[g] = bf16_to_f32(__ldg((const uint16_t*)(tp + (uint64_t)G * 256u) + g * 16u + r));
    }
    __syncthreads();
    if (tid < 4u * p.ks) {
      /* Lane (k, t) of K03: the warp of column range k, digit pair t (weight 256^t = 2^(8t)). */
      const uint32_t k = tid >> 2, t = tid & 3u;
      const uint32_t g0 = (k * G) / p.ks, g1 = ((k + 1u) * G) / p.ks;
      float tl = 0.0f;
      for (uint32_t g = g0; g < g1; g++) {
        const float fb = __uint_as_float(__float_as_uint(fe[g][1]) + (t << 26));
        tl = fmaf(__fmul_rn(sc[g], fe[g][0]), __fmul_rn((float)il[t][g], fb), tl);
      }
      part[k][t] = tl;
    }
    __syncthreads();
    if (tid == 0) {
      float v = 0.0f;
      for (uint32_t k = 0; k < p.ks; k++) v = __fadd_rn(v, __fadd_rn(__fadd_rn(part[k][0], part[k][1]), __fadd_rn(part[k][2], part[k][3])));
      logits[i] = v;
    }
    __syncthreads();
  }
}

/* k_linear_decode<W_INT4>'s numbers for one head row: the candidate's tile through the same
 * MMA sequence, one warp per column range, the activation row in B column m mod per. */
__global__ void __launch_bounds__(256) k_rescore_mma(RescoreP p) {
  __shared__ uint32_t lut[256];
  __shared__ uint32_t xs2[SPK_M2_SCREEN_MAX_D / 2]; /* FP16 pairs */
  __shared__ float sx[kMaxGroups];
  __shared__ float part[8];
  const uint32_t m = blockIdx.y, tid = threadIdx.x, nthreads = blockDim.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t n = *row_of(p.count, m);
  if (blockIdx.x >= n) return;
  const uint16_t* x = row_of(p.x, m);
  const uint32_t* ids = row_of(p.ids, m);
  float* logits = row_of(p.logits, m);
  const uint32_t G = p.groups;
  uint16_t* xs = (uint16_t*)xs2;
  for (uint32_t i = tid; i < 256u; i += nthreads) lut[i] = (uint32_t)f32_to_f16((float)(i & 15u)) | ((uint32_t)f32_to_f16((float)(i >> 4)) << 16);
  for (uint32_t c = tid; c < p.d; c += nthreads) xs[c] = f32_to_f16(bf16_to_f32(x[c]));
  __syncthreads();
  /* Σ x per group, from the FP16 values the tensor core sees, in column order from 0. */
  for (uint32_t g = tid; g < G; g += nthreads) {
    float s = 0.0f;
    for (uint32_t c = 0; c < 32u; c++) s += f16_to_f32(xs[g * 32u + c]);
    sx[g] = s;
  }
  __syncthreads();

  const uint32_t col = m % p.per;
  const uint32_t tq = lane & 3u, r_lo = lane >> 2;
  const uint32_t bmask = (lane >> 2) == col ? 0xFFFFFFFFu : 0u;
  const uint32_t* xb = xs2 + tq;
  for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
    const uint32_t id = ids[i];
    const uint32_t r = id & 15u;
    if (warp < p.ks) {
      const uint8_t* tile = p.head + (uint64_t)(id >> 4) * p.stride;
      const uint32_t g0 = warp * G / p.ks, g1 = (warp + 1u) * G / p.ks;
      float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t g = g0; g < g1; g++) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t a[4], b[2];
        uint32_t wd = __ldg((const uint32_t*)tile + (2u * g) * 32u + lane);
        a[0] = lut[wd & 255u];
        a[1] = lut[(wd >> 8) & 255u];
        a[2] = lut[(wd >> 16) & 255u];
        a[3] = lut[wd >> 24];
        b[0] = xb[g * 16u] & bmask;
        b[1] = xb[g * 16u + 4u] & bmask;
        mma_m16n8k16(c, a, b);
        wd = __ldg((const uint32_t*)tile + (2u * g + 1u) * 32u + lane);
        a[0] = lut[wd & 255u];
        a[1] = lut[(wd >> 8) & 255u];
        a[2] = lut[(wd >> 16) & 255u];
        a[3] = lut[wd >> 24];
        b[0] = xb[g * 16u + 8u] & bmask;
        b[1] = xb[g * 16u + 12u] & bmask;
        mma_m16n8k16(c, a, b);
        /* GroupScale<W_INT4>::load */
        const uint16_t* scl = (const uint16_t*)(tile + (uint64_t)G * 256u) + g * 16u;
        const unsigned long long z = __ldg((const unsigned long long*)(tile + (uint64_t)G * 288u) + g);
        const float s_lo = bf16_to_f32(__ldg(scl + r_lo)), s_hi = bf16_to_f32(__ldg(scl + r_lo + 8u));
        const float z_lo = (float)((z >> (4u * r_lo)) & 15ull), z_hi = (float)((z >> (4u * r_lo + 32u)) & 15ull);
        const float sxm = sx[g];
        tot[0] = fmaf(s_lo, fmaf(-z_lo, sxm, c[0]), tot[0]);
        tot[1] = fmaf(s_lo, fmaf(-z_lo, sxm, c[1]), tot[1]);
        tot[2] = fmaf(s_hi, fmaf(-z_hi, sxm, c[2]), tot[2]);
        tot[3] = fmaf(s_hi, fmaf(-z_hi, sxm, c[3]), tot[3]);
      }
      /* Element (tile row r, B column col): lane 4(r mod 8) + col/2, slot 2(r/8) + col mod 2. */
      if (lane == 4u * (r & 7u) + (col >> 1)) {
        const uint32_t j = 2u * (r >> 3) + (col & 1u);
        part[warp] = j == 0u ? tot[0] : j == 1u ? tot[1] : j == 2u ? tot[2] : tot[3];
      }
    }
    __syncthreads();
    if (tid == 0) {
      float v = 0.0f;
      for (uint32_t k = 0; k < p.ks; k++) v += part[k];
      logits[i] = v;
    }
    __syncthreads();
  }
}

/* ---- k_pick ----------------------------------------------------------------------------------- */

struct PickP {
  const uint32_t* count[kRows];
  const uint32_t* ids[kRows];
  const float* logits[kRows];
  uint32_t* out[kRows];            /* &argmax_out[m] */
  const uint32_t* shortlist;
  SpkStepCtl* ctl;
};

__global__ void __launch_bounds__(kPickThreads) k_pick(PickP p) {
  __shared__ Pick red[32];
  const uint32_t m = blockIdx.x, tid = threadIdx.x;
  const uint32_t n = *row_of(p.count, m);
  uint32_t* out = row_of(p.out, m);
  if (n == 0u) {
    if (tid == 0) {
      *out = SPK_NO_DRAFT;
      if (p.ctl) atomicOr(&p.ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
    }
    return;
  }
  const float* l = row_of(p.logits, m);
  uint32_t bad = 0;
  for (uint32_t i = tid; i < n; i += blockDim.x) bad |= (uint32_t)!isfinite(l[i]);
  const uint32_t id = block_argmax(l, row_of(p.ids, m), n, red);
  if (tid == 0) *out = p.shortlist ? p.shortlist[id] : id;
  if (bad && p.ctl) atomicOr(&p.ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
}

/* ---- launch plans ------------------------------------------------------------------------------ */

/* k03_linear.cu decode_smem / plan_ksplit for INT4, transcribed. */
uint32_t k03_decode_smem(uint32_t ks, uint32_t m, uint32_t k) { return 4u * (256u + 4u * ks * 128u + 512u + (k / 32u) * 8u) + (uint32_t)spk_up((uint64_t)m * k * 2u, 4); }

uint32_t k03_plan_ksplit(uint32_t tiles, uint32_t groups) {
  uint32_t ks = tiles >= 768 ? 1 : tiles >= 384 ? 2 : tiles >= 192 ? 4 : 8;
  while (ks > 1 && ks > groups) ks /= 2;
  return ks;
}

uint32_t k03_u4_smem(uint32_t groups) { return 4u * (groups * 70u + kU4Warps * 80u); }

template <int R>
SpkStatus launch_screen(SpkRt* rt, const ScreenP& p, uint32_t threads) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : 4u;
  const uint32_t smem = p.d * RP * 4u;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_q2_screen<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(SPK_M2_SCREEN_MAX_D * 4u * 4u)));
    allowed = true;
  }
  k_q2_screen<R><<<kBlocks, threads, smem, rt->stream>>>(p);
  return spk_launched(rt, "L1 q2_screen");
}

bool aligned(const void* ptr, uintptr_t a) { return ((uintptr_t)ptr & (a - 1u)) == 0u; }

}  // namespace

extern "C" SpkStatus spk_m2_draft_head_screen(SpkRt* rt, const SpkHeadArgs* a) {
  SPK_ARGS(rt, a, "L1 draft_head_screen");
  const uint32_t v = a->head.n, d = a->head.k, rows = a->rows, cap = a->cap;
  SPK_REQUIRE(rt, (a->ops & SPK_HEAD_SCREEN) && !(a->ops & SPK_HEAD_FULL), "L1: ops must ask for the screen and not for the full head");
  SPK_REQUIRE(rt, a->head.format == SPK_FMT_INT4G32_T16 && a->q2_codes.format == SPK_FMT_Q2G64_CODES && a->q2_params.format == SPK_FMT_Q2G64_PARAMS,
              "L1: needs an INT4-g32 head and its Q2 codes and parameters");
  SPK_REQUIRE(rt, v > 0 && v % 16u == 0 && d > 0 && d % 64u == 0 && v <= SPK_M2_SCREEN_MAX_VOCAB && d <= SPK_M2_SCREEN_MAX_D,
              "L1: head [%u x %u] (rows in 16s up to %u, columns in 64s up to %u)", v, d, (uint32_t)SPK_M2_SCREEN_MAX_VOCAB, (uint32_t)SPK_M2_SCREEN_MAX_D);
  const uint32_t tiles = v / 16u, groups32 = d / 32u, groups64 = d / 64u;
  const uint64_t stride = spk_up((uint64_t)groups32 * 296u, 128);
  SPK_REQUIRE(rt, a->head.dev && a->head.bytes >= (uint64_t)tiles * stride && a->head.stride_bytes == stride, "L1: the head tensor does not match its shape");
  const uint64_t codes_bytes = (uint64_t)v * d / 4u, params_bytes = (uint64_t)v * d / 16u;
  SPK_REQUIRE(rt, a->q2_codes.dev && a->q2_params.dev && a->q2_codes.bytes >= codes_bytes && a->q2_params.bytes >= params_bytes,
              "L1: the Q2 tensors do not match the head's shape");
  SPK_REQUIRE(rt, rows >= 1 && rows <= kRows && cap >= 1 && cap <= SPK_M2_SCREEN_CAP && a->row_sel == SPK_ROWS_ALL,
              "L1: %u rows, cap %u (1..=%u rows, cap 1..=%u, all rows)", rows, cap, kRows, (uint32_t)SPK_M2_SCREEN_CAP);
  SPK_REQUIRE(rt, a->margin >= 0.0f && isfinite(a->margin), "L1: margin %g", (double)a->margin);
  SPK_REQUIRE(rt, a->x && a->approx && a->cand_ids && a->cand_logits && a->argmax_out, "L1: needs x, the approx scratch, the candidate buffers and an output");
  if (!aligned(a->head.dev, 16) || !aligned(a->q2_codes.dev, 16) || !aligned(a->q2_params.dev, 4) || !aligned(a->x, 4) || !aligned(a->approx, 4) ||
      !aligned(a->cand_ids, 4) || !aligned(a->cand_logits, 4) || !aligned(a->argmax_out, 4) || !aligned(a->shortlist, 4))
    return spk_fail(rt, SPK_E_UNSUPPORTED, "L1: the head and Q2 codes must be 16-byte aligned, every other buffer 4-byte aligned");

  /* Per-row bases, resolved here (no `pointer + parameter · scale` on the device). */
  const uint64_t pitch = (uint64_t)v + kBlocks;
  const uint16_t* xr[kRows] = {};
  float* ar[kRows] = {};
  float* mr[kRows] = {};
  uint32_t* ir[kRows] = {};
  float* lr[kRows] = {};
  for (uint32_t m = 0; m < rows; m++) {
    xr[m] = (const uint16_t*)a->x + (uint64_t)m * d;
    ar[m] = (float*)a->approx + m * pitch;
    mr[m] = ar[m] + v;
    ir[m] = a->cand_ids + (uint64_t)m * cap;
    lr[m] = a->cand_logits + (uint64_t)m * cap;
  }

  ScreenP sp = {};
  sp.codes = (const uint4*)a->q2_codes.dev;
  sp.params = (const uint32_t*)a->q2_params.dev;
  sp.tiles = tiles;
  sp.groups = groups64;
  sp.d = d;
  for (uint32_t m = 0; m < kRows; m++) {
    sp.x[m] = xr[m];
    sp.approx[m] = ar[m];
    sp.maxima[m] = mr[m];
  }
  const uint32_t threads = (uint32_t)spk_up(16u * ((tiles + kBlocks - 1u) / kBlocks), 32);
  switch (rows) {
    case 1: SPK_TRY(launch_screen<1>(rt, sp, threads)); break;
    case 2: SPK_TRY(launch_screen<2>(rt, sp, threads)); break;
    case 3: SPK_TRY(launch_screen<3>(rt, sp, threads)); break;
    default: SPK_TRY(launch_screen<4>(rt, sp, threads)); break;
  }

  SelectP se = {};
  for (uint32_t m = 0; m < kRows; m++) {
    se.approx[m] = ar[m];
    se.maxima[m] = mr[m];
    se.ids[m] = ir[m];
  }
  se.margin = a->margin;
  se.v = v;
  se.cap = cap;
  se.chunk = (v + kSelectThreads - 1u) / kSelectThreads * 32u;
  k_q2_select<<<rows, kSelectThreads, 0, rt->stream>>>(se);
  SPK_TRY(spk_launched(rt, "L1 q2_select"));

  /* The path the full head takes on this call (spk_linear_launch → launch_tiles). */
  RescoreP rp = {};
  rp.head = (const uint8_t*)a->head.dev;
  rp.stride = stride;
  rp.d = d;
  rp.groups = groups32;
  for (uint32_t m = 0; m < kRows; m++) {
    rp.x[m] = xr[m];
    rp.count[m] = (const uint32_t*)mr[m];
    rp.ids[m] = ir[m];
    rp.logits[m] = lr[m];
  }
  const dim3 grid(cap < kRescoreGrid ? cap : kRescoreGrid, rows);
  const bool u4 = rows <= kU4MaxRows && groups32 % 16u == 0u && k03_u4_smem(groups32) <= kK03SmemLimit;
  if (u4) {
    rp.ks = 1;
    for (uint32_t c : {12u, 8u, 6u, 4u, 3u, 2u}) {
      if (c * 4u <= groups32 && tiles * c <= kU4Blocks * kU4Warps) {
        rp.ks = c;
        break;
      }
    }
    rp.per = 1;
    k_rescore_u4<<<grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, rt->stream>>>(rp);
    SPK_TRY(spk_launched(rt, "L1 rescore_u4"));
  } else {
    uint32_t ks = k03_plan_ksplit(tiles, groups32), per = rows;
    while (per > 1u && k03_decode_smem(ks, per, d) > kK03SmemLimit) per--;
    while (ks > 1u && k03_decode_smem(ks, per, d) > kK03SmemLimit) ks /= 2;
    rp.ks = ks;
    rp.per = per;
    k_rescore_mma<<<grid, 32u * (ks > 4u ? ks : 4u), 0, rt->stream>>>(rp);
    SPK_TRY(spk_launched(rt, "L1 rescore_mma"));
  }

  PickP pp = {};
  for (uint32_t m = 0; m < kRows; m++) {
    pp.count[m] = (const uint32_t*)mr[m];
    pp.ids[m] = ir[m];
    pp.logits[m] = lr[m];
    pp.out[m] = m < rows ? a->argmax_out + m : nullptr;
  }
  pp.shortlist = a->shortlist;
  pp.ctl = a->ctl;
  k_pick<<<rows, kPickThreads, 0, rt->stream>>>(pp);
  return spk_launched(rt, "L1 pick");
}

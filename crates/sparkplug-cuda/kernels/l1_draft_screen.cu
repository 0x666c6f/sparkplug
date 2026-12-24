/* l1_draft_screen.cu — lever L1, `spk_m2_draft_head_screen` (sparkplug_m2.h; ROADMAP.md §5 item 7).
 *
 * The draft head (INT4G32_T16 [V, D], 79.6 MB for NemoChonk-Nano) read through its 2-bit copy
 * (Q2G64_CODES / Q2G64_PARAMS, WEIGHT_FORMAT.md §6.7, 43 MB): approximate logits of every row, the
 * candidates within a shrinking margin of the best, their exact INT4 logits, and the argmax of
 * those. The CPU definition is src/levers/l1_draft_screen.rs (`screen`, `select`); tests/m2_l1.rs
 * holds this file to it and to the device full head.
 *
 * Four stages, nothing read back by the host (CUDA_KERNELS.md §1.2):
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
 *   k_rescore_u4 / k_rescore_mma (head_rescore.cuh, shared with K13's screen of the main head)
 *                   <<<(min(cap, 128), rows), 32 · max(4, KS)>>>   a block per
 *                   candidate (grid-stride over the n candidates), the exact logit by the
 *                   arithmetic of the device full head (below).
 *   k_pick          <<<rows, 128>>>   argmax of the n exact logits (argmax.cuh: largest, ties to
 *                   the lower id, a NaN in first place stays), through the shortlist;
 *                   optional top probability over the exact candidates for each MTP draft;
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
 *   (D/32) % 16 = 0 → k_linear_u4, or for a window of several rows k_linear_u4_rows, which gives
 *       every row the one-row kernel's bits: this file takes this path at any number of rows. The fixed point is per 32-column group: its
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
 * The rows of a call are one entry's, or those of up to SPK_MAX_ENTRIES entries of a step program
 * (SpkHeadArgs::entry_rows; the drafter's have one row each): the copy is streamed once for up to
 * kScreenRows rows per launch, each with its own bits, and an entry's fault goes to its own control block. More
 * than four rows leave no shared memory for a second block on an SM, so a 44,800-token shortlist uses 48 blocks.
 *
 * Rows are found by a base and a byte stride (common.cuh, row_at).
 */
#include "argmax.cuh"
#include "head_rescore.cuh"
#include "sampler_math.cuh"

#include "sparkplug_m2.h"

#ifndef SPK_L2HINT_L1
#define SPK_L2HINT_L1 0 /* spk_ld_weight: the draft screen's Q2 code and parameter words (common.cuh) */
#endif
#define L1_LDW(ptr) spk_ld_weight<SPK_L2HINT_L1>(ptr)

namespace {

constexpr uint32_t kBlocks = SPK_M2_SCREEN_BLOCKS;
constexpr uint32_t kLevels = SPK_M2_SCREEN_LEVELS;
constexpr uint32_t kSelectThreads = 1024;
constexpr uint32_t kPickThreads = 128;
constexpr uint32_t kScreenRows = 8; /* k_q2_screen<8> stages (d + 32) * 8 floats */
constexpr uint32_t kDraftBlocks = 48;      /* the grid over more than four rows: one block per SM */
constexpr uint32_t kDraftSmem = 101376;    /* what the device allows a block */

static_assert(kBlocks == 64 && kLevels == 6, "the screen's block maxima and levels");

__device__ __forceinline__ float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

/* The rule's level j scales the margin by 2^-j, the last level by 0 (l1_draft_screen.rs `margins`). */
__device__ __forceinline__ float level_factor(uint32_t j) { return j + 1u < kLevels ? __uint_as_float((127u - j) << 23) : 0.0f; }

/* ---- k_q2_screen ---------------------------------------------------------------------------- */

struct ScreenP {
  const uint4* codes;              /* Q2G64_CODES: per (tile, group of 64) 64 words = 16 uint4 */
  const uint32_t* params;          /* Q2G64_PARAMS: per (tile, group, row) FP16 step | FP16 offset << 16 */
  const uint16_t* x;               /* BF16 activation rows, x_stride apart */
  float* approx;                   /* row m at m · approx_stride */
  float* maxima;                   /* approx + V: the 64 block maxima of row m, at the same stride */
  uint64_t x_stride, approx_stride;
  uint32_t tiles, groups, d;       /* groups = D / 64 */
  uint32_t rows;
};

/* fp16(q · step + offset), as q2_decode computes it: an f32 product, an f32 sum, one rounding. */
__device__ __forceinline__ float q2_value(float q, float step, float off) { return round_f16(__fadd_rn(__fmul_rn(q, step), off)); }

template <int R>
__global__ void __launch_bounds__(1024) k_q2_screen(ScreenP p) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : R <= 4 ? 4u : 8u;
  extern __shared__ float xs[]; /* [d][RP]: fp16(x) as f32, padded rows zero */
  __shared__ float wmax[32][R];
  const uint32_t tid = threadIdx.x, nthreads = blockDim.x, warp = tid >> 5, lane = tid & 31u;
#pragma unroll
  for (uint32_t m = 0; m < RP; m++) {
    const bool have = m < (uint32_t)R && m < p.rows;
    const uint16_t* xm = row_at(p.x, p.x_stride, have ? m : 0u);
    for (uint32_t c = tid; c < p.d; c += nthreads) xs[c * RP + m] = have ? round_f16(bf16_to_f32(xm[c])) : 0.0f;
  }
  __syncthreads();

  const uint32_t t0 = blockIdx.x * p.tiles / gridDim.x, t1 = (blockIdx.x + 1u) * p.tiles / gridDim.x;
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
    uint4 n0 = L1_LDW(cw), n1 = L1_LDW(cw + 8);
    uint32_t np = L1_LDW(pw);
    for (uint32_t g = 0; g < p.groups; g++) {
      const uint4 c0 = n0, c1 = n1;
      const uint32_t pc = np;
      if (g + 1u < p.groups) {
        n0 = L1_LDW(cw + (g + 1u) * 16u);
        n1 = L1_LDW(cw + (g + 1u) * 16u + 8u);
        np = L1_LDW(pw + (g + 1u) * 16u);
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
        if constexpr (RP == 8u) {
#pragma unroll
          for (int m = 0; m < 8; m += 4) {
            const float4 xv = *(const float4*)(xg + c * 8u + (uint32_t)m);
            acc[m] = fmaf(wv, xv.x, acc[m]);
            acc[m + 1] = fmaf(wv, xv.y, acc[m + 1]);
            acc[m + 2] = fmaf(wv, xv.z, acc[m + 2]);
            acc[m + 3] = fmaf(wv, xv.w, acc[m + 3]);
          }
        } else if constexpr (RP == 4u) {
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
    for (int m = 0; m < R; m++) {
      if ((uint32_t)m < p.rows) row_at(p.approx, p.approx_stride, (uint32_t)m)[row] = acc[m];
    }
  }
  /* The block's maximum per activation row; NaN is never a maximum (fmaxf), as in `select`. */
#pragma unroll
  for (int m = 0; m < R; m++) {
    float mv = live ? acc[m] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
    if (lane == 0) wmax[warp][m] = mv;
  }
  __syncthreads();
  if (tid < (uint32_t)R && tid < p.rows) {
    float b = -INFINITY;
    for (uint32_t w = 0; w < (nthreads + 31u) / 32u; w++) b = fmaxf(b, wmax[w][tid]);
    float* mx = row_at(p.maxima, p.approx_stride, tid);
    mx[blockIdx.x] = b;
    /* k_q2_select reads kBlocks maxima whatever the grid. */
    if (blockIdx.x == 0u)
      for (uint32_t i = gridDim.x; i < kBlocks; i++) mx[i] = -INFINITY;
  }
}

/* ---- k_q2_select ---------------------------------------------------------------------------- */

struct SelectP {
  const float* approx;
  float* maxima;                   /* in: the 64 block maxima; out: [0] = the candidate count n (u32) */
  uint32_t* ids;                   /* cand_ids, `cap` per row */
  uint64_t approx_stride, ids_stride;
  float margin;
  uint32_t v, cap, chunk;          /* chunk: rows per warp, a multiple of 32 */
};

__global__ void __launch_bounds__(kSelectThreads) k_q2_select(SelectP p) {
  __shared__ uint32_t wcnt[32][kLevels];
  __shared__ uint32_t woff[32];
  __shared__ float s_best;
  __shared__ uint32_t s_level, s_n;
  const uint32_t m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const float* a = row_at(p.approx, p.approx_stride, m);
  float* maxima = row_at(p.maxima, p.approx_stride, m);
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
  uint32_t* out = row_at(p.ids, p.ids_stride, m);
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

/* ---- k_pick ----------------------------------------------------------------------------------- */

struct PickP {
  const uint32_t* count;           /* row m at m · count_stride */
  const uint32_t* ids;
  const float* logits;
  uint32_t* out;                   /* argmax_out: row m at m · out_stride */
  const uint32_t* shortlist;
  SpkStepCtl* ctl;                 /* or NULL: entry m / entry_rows gets NUMERIC_FAULT */
  uint64_t count_stride, cand_stride, out_stride, ctl_stride;
  uint32_t entry_rows, draft_index;
};

/* Where the top probability of the draft at `out` goes, or NULL. Only the MTP caller supplies a window
 * index: `out` is that entry of window_ids then, and the fault reporting pointer stays null. To be called
 * where the value is written: held through the pick, the pointer would cost two registers. */
__device__ __forceinline__ float* confidence_of(uint32_t* out, uint32_t draft_index) {
  if (!draft_index) return nullptr;
  SpkStepCtl* window = (SpkStepCtl*)((uintptr_t)out - offsetof(SpkStepCtl, window_ids) - sizeof(uint32_t) * draft_index);
  return window->flags_in & SPK_CTL_IN_DRAFT_CONFIDENCE ? &window->draft_confidence[draft_index - 1u] : nullptr;
}

__global__ void __launch_bounds__(kPickThreads) k_pick(PickP p) {
  __shared__ Pick red[kPickThreads / 32];
  const uint32_t m = blockIdx.x, tid = threadIdx.x;
  const uint32_t n = *row_at(p.count, p.count_stride, m);
  uint32_t* out = row_at(p.out, p.out_stride, m);
  SpkStepCtl* ctl = p.ctl ? row_at(p.ctl, p.ctl_stride, m / p.entry_rows) : nullptr;
  if (n == 0u) {
    if (tid == 0) {
      *out = SPK_NO_DRAFT;
      if (float* confidence = confidence_of(out, p.draft_index)) *confidence = 0.0f;
      if (ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
    }
    return;
  }
  const float* l = row_at(p.logits, p.cand_stride, m);
  uint32_t bad = 0;
  for (uint32_t i = tid; i < n; i += blockDim.x) bad |= (uint32_t)!isfinite(l[i]);
  if (bad && ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
  const Pick best = block_pick(l, row_at(p.ids, p.cand_stride, m), n, red);
  if (tid == 0) *out = p.shortlist ? p.shortlist[best.id] : best.id;
  float* confidence = confidence_of(out, p.draft_index);
  if (!confidence) return;

  // Max-shifted softmax. The winner contributes exactly one, even for extreme logits.
  // An invalid candidate makes the whole estimate unavailable without changing the pick.
  __shared__ float sums[kPickThreads / 32];
  float sum = 0.0f;
  for (uint32_t i = tid; i < n; i += blockDim.x) sum += expf(l[i] - best.v);
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
  if ((tid & 31u) == 0) sums[tid >> 5] = sum;
  const int invalid = __syncthreads_or(bad);
  if (tid == 0) {
    float total = 0.0f;
    for (float partial : sums) total += partial;
    *confidence = invalid ? 0.0f : 1.0f / total;
  }
}

/* ---- k_pick_draw (SPK_HEAD_DRAW) --------------------------------------------------------------- */

/* The confidence of k_pick, for the entries that ask for it. */
__device__ __forceinline__ void pick_confidence(const float* l, uint32_t n, Pick best, uint32_t bad, float* confidence, float* sums) {
  const uint32_t tid = threadIdx.x;
  float sum = 0.0f;
  for (uint32_t i = tid; i < n; i += blockDim.x) sum += expf(l[i] - best.v);
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
  if ((tid & 31u) == 0) sums[tid >> 5] = sum;
  const int invalid = __syncthreads_or(bad);
  if (tid == 0) {
    float total = 0.0f;
    for (uint32_t i = 0; i < kPickThreads / 32u; i++) total += sums[i];
    *confidence = invalid ? 0.0f : 1.0f / total;
  }
}

/* k_pick for the drafts of an MTP window (draft_index != 0), with a sampled draft for the entries
 * whose control block names draft records and a drafter's temperature above 0; every other entry
 * gets k_pick's token and confidence.
 *
 * The draft (sparkplug-core `sampled_drafts::draft_dist`, `draw_draft`): of the exact candidates,
 * those of weight exp64(l/Td − best/Td) >= max(min_p, 0.005), by (logit descending, vocabulary id
 * ascending), each with that weight rounded to single precision; the token is the inverse-CDF draw
 * over the weights in order, summed in double precision, with the variate of the draft's stream at
 * the position the draft is for. The record gets the token and the list, which is what K14 tests the
 * row against (SPK_SV_COUPLED). No candidates, a logit that is no number or nothing weighable: the
 * token of k_pick, and a record without a distribution, which no row is coupled to.
 *
 * Draft 1 begins the generation that is not current and makes it current: the one this step's K14
 * read stays as it was. */
__global__ void __launch_bounds__(kPickThreads) k_pick_draw(PickP p) {
  __shared__ Pick red[kPickThreads / 32];
  __shared__ float sums[kPickThreads / 32];
  __shared__ uint32_t count;
  __shared__ uint32_t kid[SPK_DRAFT_KEEP];
  __shared__ float klg[SPK_DRAFT_KEEP];
  __shared__ uint32_t sid[SPK_DRAFT_KEEP];
  __shared__ float sw[SPK_DRAFT_KEEP];
  const uint32_t m = blockIdx.x, tid = threadIdx.x;
  const uint32_t n = *row_at(p.count, p.count_stride, m);
  uint32_t* out = row_at(p.out, p.out_stride, m);
  SpkStepCtl* window = (SpkStepCtl*)((uintptr_t)out - offsetof(SpkStepCtl, window_ids) - sizeof(uint32_t) * p.draft_index);
  const uint32_t j = p.draft_index - 1u;
  const float td = window->draft_temperature;
  SpkDraft* rec = nullptr;
  if (window->draft_records != 0u && td > 0.0f) {
    const uint32_t gen = (window->draft_gen ^ (j == 0u ? 1u : 0u)) & 1u;
    SpkDraftGen* g = (SpkDraftGen*)window->draft_records + gen;
    rec = &g->drafts[j];
    if (tid == 0 && j == 0u) {
      g->position = window->position;
      g->reserved = 0u;
      for (uint32_t later = 1; later < (uint32_t)SPK_DRAFT_SLOTS; later++) g->drafts[later].n = 0u;
    }
  }
  const float min_p = fmaxf(window->min_p, 0.005f);
  const uint64_t seed = window->request_seed, position = window->position + p.draft_index;
  float* confidence = window->flags_in & SPK_CTL_IN_DRAFT_CONFIDENCE ? &window->draft_confidence[j] : nullptr;
  SpkStepCtl* ctl = p.ctl ? row_at(p.ctl, p.ctl_stride, m / p.entry_rows) : nullptr;
  /* Every thread has read the control block by the first barrier below; thread 0 writes it after. */
  if (n == 0u) {
    __syncthreads();
    if (tid == 0) {
      *out = SPK_NO_DRAFT;
      if (confidence) *confidence = 0.0f;
      if (ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
      if (rec) {
        rec->token = SPK_NO_DRAFT;
        rec->n = 0u;
        if (j == 0u) window->draft_gen = (window->draft_gen ^ 1u) & 1u;
      }
    }
    return;
  }
  const float* l = row_at(p.logits, p.cand_stride, m);
  const uint32_t* ids = row_at(p.ids, p.cand_stride, m);
  uint32_t bad = 0;
  for (uint32_t i = tid; i < n; i += blockDim.x) bad |= (uint32_t)!isfinite(l[i]);
  if (bad && ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
  const Pick best = block_pick(l, ids, n, red);
  const uint32_t greedy = p.shortlist ? p.shortlist[best.id] : best.id;
  if (tid == 0) count = 0u;
  const int invalid = __syncthreads_or(bad);
  uint32_t kept = 0;
  if (rec && !invalid) {
    const float mx = __fdiv_rn(best.v, td);
    for (uint32_t i = tid; i < n; i += blockDim.x) {
      const float li = l[i];
      if (!(exp64((double)rel_logit(li, td, mx)) >= (double)min_p)) continue;
      const uint32_t slot = atomicAdd(&count, 1u);
      if (slot < (uint32_t)SPK_DRAFT_KEEP) {
        kid[slot] = p.shortlist ? p.shortlist[ids[i]] : ids[i];
        klg[slot] = li;
      }
    }
    __syncthreads();
    kept = count <= (uint32_t)SPK_DRAFT_KEEP ? count : 0u;
    for (uint32_t i = tid; i < kept; i += blockDim.x) {
      const float li = klg[i];
      const uint32_t idi = kid[i];
      uint32_t rank = 0;
      for (uint32_t o = 0; o < kept; o++) {
        const float lo = klg[o];
        const uint32_t ido = kid[o];
        rank += (lo > li || (lo == li && (ido < idi || (ido == idi && o < i)))) ? 1u : 0u;
      }
      sid[rank] = idi;
      sw[rank] = (float)exp64((double)rel_logit(li, td, mx));
    }
    __syncthreads();
    for (uint32_t i = tid; i < kept; i += blockDim.x) {
      rec->ids[i] = sid[i];
      rec->weights[i] = sw[i];
    }
  }
  if (tid == 0) {
    uint32_t token = greedy;
    if (kept > 0u) {
      double total = 0.0;
      for (uint32_t i = 0; i < kept; i++) total = __dadd_rn(total, (double)sw[i]);
      const double u = __dmul_rn(uniform53(seed, position, SPK_STREAM_DRAFT), total);
      double cum = 0.0;
      uint32_t pick = kept - 1u;
      for (uint32_t i = 0; i < kept; i++) {
        cum = __dadd_rn(cum, (double)sw[i]);
        if (u < cum) {
          pick = i;
          break;
        }
      }
      token = sid[pick];
    }
    *out = token;
    if (rec) {
      rec->token = token;
      rec->n = kept;
      if (j == 0u) window->draft_gen = (window->draft_gen ^ 1u) & 1u;
    }
  }
  if (confidence) pick_confidence(l, n, best, bad, confidence, sums);
}

/* ---- launch plans ------------------------------------------------------------------------------ */
template <int R>
SpkStatus launch_screen(SpkRt* rt, const ScreenP& p) {
  constexpr uint32_t RP = R == 1 ? 1u : R == 2 ? 2u : R <= 4 ? 4u : 8u;
  const uint32_t smem = p.d * RP * 4u;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_q2_screen<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(R <= 4 ? SPK_M2_SCREEN_MAX_D * 4u * 4u : kDraftSmem - 32u * 4u * R)));
    allowed = true;
  }
  /* A wider vocabulary needs all 64 blocks to stay within 1024 threads. */
  const uint32_t blocks = R <= 4 || p.tiles > kDraftBlocks * 64u ? kBlocks : kDraftBlocks;
  const uint32_t threads = (uint32_t)spk_up(16u * ((p.tiles + blocks - 1u) / blocks), 32);
  SPK_REQUIRE(rt, threads <= 1024u && p.rows <= R && smem + 32u * R * sizeof(float) <= kDraftSmem, "L1: invalid screen tile");
  k_q2_screen<R><<<blocks, threads, smem, spk_stream(rt)>>>(p);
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
  /* One entry of up to four rows, or whole entries. */
  const uint32_t entry_rows = a->entry_rows ? a->entry_rows : rows;
  SPK_REQUIRE(rt, rows >= 1 && rows <= (a->entry_rows ? SPK_MAX_ENTRIES : kRows) && rows % entry_rows == 0 && cap >= 1 && cap <= SPK_M2_SCREEN_CAP && a->row_sel == SPK_ROWS_ALL,
              "L1: %u rows (%u per entry), cap %u (1..=%u rows of one entry, cap 1..=%u, all rows)", rows, a->entry_rows, cap, kRows, (uint32_t)SPK_M2_SCREEN_CAP);
  SPK_REQUIRE(rt, !a->draft_index || (a->draft_index <= 7 && entry_rows == 1 && a->argmax_stride == sizeof(SpkStepCtl)),
              "L1: draft index requires one window_ids[1..7] output per control block");
  SPK_REQUIRE(rt, a->margin >= 0.0f && isfinite(a->margin), "L1: margin %g", (double)a->margin);
  SPK_REQUIRE(rt, a->x && a->approx && a->cand_ids && a->cand_logits && a->argmax_out, "L1: needs x, the approx scratch, the candidate buffers and an output");
  if (!aligned(a->head.dev, 16) || !aligned(a->q2_codes.dev, 16) || !aligned(a->q2_params.dev, 4) || !aligned(a->x, 4) || !aligned(a->approx, 4) ||
      !aligned(a->cand_ids, 4) || !aligned(a->cand_logits, 4) || !aligned(a->argmax_out, 4) || !aligned(a->shortlist, 4))
    return spk_fail(rt, SPK_E_UNSUPPORTED, "L1: the head and Q2 codes must be 16-byte aligned, every other buffer 4-byte aligned");

  ScreenP sp = {};
  sp.codes = (const uint4*)a->q2_codes.dev;
  sp.params = (const uint32_t*)a->q2_params.dev;
  sp.x = (const uint16_t*)a->x;
  sp.approx = (float*)a->approx;
  sp.maxima = sp.approx + v;
  sp.x_stride = (uint64_t)d * 2u;
  sp.approx_stride = ((uint64_t)v + kBlocks) * 4u;
  sp.tiles = tiles;
  sp.groups = groups64;
  sp.d = d;
  sp.rows = rows;
  /* Eight rows of a wider head than the model's do not fit a block: four at a time. */
  const uint32_t per = (d + 32u) * kScreenRows * sizeof(float) <= kDraftSmem ? kScreenRows : kRows;
  for (uint32_t r = 0; r < rows; r += per) {
    ScreenP q = sp;
    q.x = row_at(sp.x, sp.x_stride, r);
    q.approx = row_at(sp.approx, sp.approx_stride, r);
    q.maxima = q.approx + v;
    q.rows = rows - r < per ? rows - r : per;
    switch (q.rows) {
      case 1: SPK_TRY(launch_screen<1>(rt, q)); break;
      case 2: SPK_TRY(launch_screen<2>(rt, q)); break;
      case 3: SPK_TRY(launch_screen<3>(rt, q)); break;
      case 4: SPK_TRY(launch_screen<4>(rt, q)); break;
      default: SPK_TRY(launch_screen<kScreenRows>(rt, q)); break;
    }
  }

  SelectP se = {};
  se.approx = sp.approx;
  se.maxima = sp.maxima;
  se.ids = a->cand_ids;
  se.approx_stride = sp.approx_stride;
  se.ids_stride = (uint64_t)cap * 4u;
  se.margin = a->margin;
  se.v = v;
  se.cap = cap;
  se.chunk = (v + kSelectThreads - 1u) / kSelectThreads * 32u;
  k_q2_select<<<rows, kSelectThreads, 0, spk_stream(rt)>>>(se);
  SPK_TRY(spk_launched(rt, "L1 q2_select"));

  /* The path the full head takes for a row (spk_linear_launch → launch_tiles). */
  RescoreP rp = {};
  rp.head = (const uint8_t*)a->head.dev;
  rp.stride = stride;
  rp.x = sp.x;
  rp.count = (const uint32_t*)sp.maxima;
  rp.ids = a->cand_ids;
  rp.logits = a->cand_logits;
  rp.x_stride = sp.x_stride;
  rp.count_stride = sp.approx_stride;
  rp.cand_stride = se.ids_stride;
  rp.entry_rows = 1;
  rp.d = d;
  rp.groups = groups32;
  SPK_TRY(launch_rescore(rt, rp, rows, tiles, cap, "L1 rescore_u4", "L1 rescore_mma"));

  PickP pp = {};
  pp.count = rp.count;
  pp.ids = a->cand_ids;
  pp.logits = a->cand_logits;
  pp.out = a->argmax_out;
  pp.shortlist = a->shortlist;
  pp.ctl = a->ctl;
  pp.count_stride = rp.count_stride;
  pp.cand_stride = rp.cand_stride;
  pp.out_stride = a->argmax_stride ? a->argmax_stride : 4u;
  pp.ctl_stride = sizeof(SpkStepCtl);
  pp.entry_rows = entry_rows;
  pp.draft_index = a->draft_index;
  if ((a->ops & SPK_HEAD_DRAW) && a->draft_index) {
    /* Opt-in (sampled drafts). Every other program launches k_pick, as it always did. */
    k_pick_draw<<<rows, kPickThreads, 0, spk_stream(rt)>>>(pp);
    return spk_launched(rt, "L1 pick_draw");
  }
  k_pick<<<rows, kPickThreads, 0, spk_stream(rt)>>>(pp);
  return spk_launched(rt, "L1 pick");
}

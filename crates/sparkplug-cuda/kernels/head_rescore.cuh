/* head_rescore.cuh — the exact logits of a head's candidate rows by the arithmetic of the device
 * full head (K13 → spk_linear_launch, F32 epilogue, k03_linear.cu), bit for bit what K13's FULL
 * path gives the same row on the same call. Shared by L1's screen of the draft head
 * (l1_draft_screen.cu, whose header comment describes the numerics) and K13's screen of the main
 * head (k13_screen.cu); tests/m2_l1.rs and tests/head_screen.rs hold it to the full head.
 *
 * A copy of K03's arithmetic, not a call into it: a change of K03's order, its K-split plan or
 * ptxas's contraction of its update must be mirrored here.
 */
#ifndef SPARKPLUG_HEAD_RESCORE_CUH
#define SPARKPLUG_HEAD_RESCORE_CUH

#include "common.cuh"
#include "sparkplug_m2.h"

namespace {

constexpr uint32_t kRows = SPK_M2_SCREEN_ROWS;
constexpr uint32_t kRescoreGrid = 128;              /* blocks per activation row; candidates grid-stride */
constexpr uint32_t kMaxGroups = SPK_M2_SCREEN_MAX_D / 32u;
constexpr uint32_t kK03SmemLimit = 98304;           /* k03_linear.cu kSmemLimit */
constexpr uint32_t kU4Warps = 24, kU4Blocks = 96;   /* k03_linear.cu launch_u4 */
constexpr uint32_t kU4MaxRows = 4;                  /* k03_linear.cu: rows of a window on the 4-bit path */
constexpr uint32_t kU4MaxKs = 12;                   /* its largest column split */

/* Element m of a per-row pointer array of the kernel parameters, by selection: an index that is
 * not a compile-time constant would make nvcc copy the whole parameter struct to local memory. */
template <class T>
__device__ __forceinline__ T row_of(const T (&arr)[kRows], uint32_t m) {
  static_assert(kRows == 4, "row_of selects among four rows");
  return m == 0u ? arr[0] : m == 1u ? arr[1] : m == 2u ? arr[2] : arr[3];
}

/* ---- exact logits: the device full head's arithmetic ------------------------------------------ */

struct RescoreP {
  const uint8_t* head;             /* INT4G32_T16 tiles */
  uint64_t stride;                 /* bytes per tile */
  const uint16_t* x[kRows];
  const uint32_t* count[kRows];    /* n per row: L1's (const uint32_t*)maxima[m], K13's &ctl->cand_count[m] */
  const uint32_t* ids[kRows];
  float* logits[kRows];            /* cand_logits row starts */
  uint32_t d, groups;              /* groups = D / 32 */
  uint32_t ks;                     /* K03's column ranges per tile on its path */
  uint32_t per;                    /* k_rescore_mma: rows per K03 decode pass (B column = m mod per) */
  SpkStepCtl* fault;               /* or NULL: gets NUMERIC_FAULT on a non-finite exact logit */
};

__device__ __forceinline__ void store_exact(const RescoreP& p, float* logits, uint32_t i, float v) {
  logits[i] = v;
  if (p.fault && !isfinite(v)) atomicOr(&p.fault->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
}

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
      store_exact(p, logits, i, v);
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
      store_exact(p, logits, i, v);
    }
    __syncthreads();
  }
}


/* k03_linear.cu decode_smem / plan_ksplit for INT4, transcribed. */
uint32_t k03_decode_smem(uint32_t ks, uint32_t m, uint32_t k) { return 4u * (256u + 4u * ks * 128u + 512u + (k / 32u) * 8u) + (uint32_t)spk_up((uint64_t)m * k * 2u, 4); }

uint32_t k03_plan_ksplit(uint32_t tiles, uint32_t groups) {
  uint32_t ks = tiles >= 768 ? 1 : tiles >= 384 ? 2 : tiles >= 192 ? 4 : 8;
  while (ks > 1 && ks > groups) ks /= 2;
  return ks;
}

uint32_t k03_u4_smem(uint32_t groups) { return 4u * (groups * 70u + kU4Warps * 80u); }

/* The exact logits of the candidates `rp` names (rows × at most `cap`), on the path the full head
 * takes for this call (spk_linear_launch → launch_tiles): k_rescore_u4 where K03 takes the 4-bit
 * integer path, k_rescore_mma where it takes k_linear_decode<INT4>. Sets rp.ks and rp.per. */
SpkStatus launch_rescore(SpkRt* rt, RescoreP rp, uint32_t rows, uint32_t tiles, uint32_t cap, const char* what_u4, const char* what_mma) {
  const uint32_t groups32 = rp.groups, d = rp.d;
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
    k_rescore_u4<<<grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, spk_stream(rt)>>>(rp);
    return spk_launched(rt, what_u4);
  }
  uint32_t ks = k03_plan_ksplit(tiles, groups32), per = rows;
  while (per > 1u && k03_decode_smem(ks, per, d) > kK03SmemLimit) per--;
  while (ks > 1u && k03_decode_smem(ks, per, d) > kK03SmemLimit) ks /= 2;
  rp.ks = ks;
  rp.per = per;
  k_rescore_mma<<<grid, 32u * (ks > 4u ? ks : 4u), 0, spk_stream(rt)>>>(rp);
  return spk_launched(rt, what_mma);
}

}  // namespace

#endif /* SPARKPLUG_HEAD_RESCORE_CUH */
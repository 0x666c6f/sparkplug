/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): the rotation of W25's activations.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k03_linear.cuh — what K03's kernel files share (k03_linear.cu: one row, a window, prefill;
 * k03_batch.cu: the rows of a step program over several slots): the launch parameters, the tile
 * formats as tensor-core operands, the fixed-point activations of the integer path, the epilogues,
 * and the column split, which is the order of a row's sums and so a function of the matrix alone.
 */
#ifndef SPARKPLUG_K03_LINEAR_CUH
#define SPARKPLUG_K03_LINEAR_CUH

#include "common.cuh"

#ifndef SPK_L2HINT_K03
#define SPK_L2HINT_K03 (SPK_L2_HINTS ? 2 : 0) /* spk_ld_weight: the decode kernels' weight words (common.cuh); G-L2, M2_NOTES.md §9 */
#endif
#define K03_LDW(ptr) spk_ld_weight<SPK_L2HINT_K03>(ptr, l2_policy)

namespace {

enum { W_INT4 = 0, W_MXFP8 = 1, W_BF16 = 2 };   /* W_BF16: row-major BF16, 16 rows as one "tile" */

constexpr uint32_t kSmemLimit = 98304;     /* per block; the device allows 101,376 (opt-in) */

struct LinP {
  const uint8_t* w;       /* tiles, or row-major BF16 */
  uint64_t stride;        /* bytes per tile */
  const uint16_t* x;      /* BF16 [rows, K] */
  void* y;
  const uint16_t* add;    /* BF16 [rows, N] (ADD_BF16) */
  const SpkStepCtl* ctl;
  uint64_t wht_mask;
  float clamp;
  uint32_t n, k, m;       /* N, K, rows of this launch */
  uint32_t epilogue, row_sel, ksplit;
  uint32_t rounds;        /* k_linear_u4: passes of a block over its share of the tiles */
  uint32_t slab;          /* k_linear_gemm: row blocks per slab of the grid */
};

/* ---- shared pieces --------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t half_bits(float v) { return (uint32_t)__half_as_ushort(__float2half_rn(v)); }

/* E4M3 code → float (numerics::e4m3_to_f32). */
__device__ __forceinline__ float e4m3_value(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  float v;
  if (e == 15u && m == 7u) {
    v = __uint_as_float(0x7FC00000u);
  } else if (e == 0u) {
    v = (float)m * 0.001953125f; /* m/8 · 2^-6 */
  } else {
    v = __uint_as_float(((e + 120u) << 23) | (m << 20));
  }
  return (c & 0x80u) ? -v : v;
}

/* The byte → operand table: INT4, both nibbles of a byte as an FP16 pair; MXFP8, one E4M3 code. */
template <int FMT>
__device__ __forceinline__ void build_lut(uint32_t* lut, uint32_t tid, uint32_t nthreads) {
  for (uint32_t i = tid; i < 256u; i += nthreads) {
    if (FMT == W_INT4) {
      lut[i] = half_bits((float)(i & 15u)) | (half_bits((float)(i >> 4)) << 16);
    } else if (FMT == W_MXFP8) {
      lut[i] = half_bits(e4m3_value(i));
    } else {
      lut[i] = 0u;
    }
  }
}

/* The A fragment of lane `lane` for sub-tile `sub` (= 2g + s) of a tile, in two halves: the
 * lane's raw words (what is in flight), then the fragment. `k` is the row length of a row-major
 * BF16 matrix, `l2_policy` the kernel's (spk_l2_policy). */
template <int FMT>
__device__ __forceinline__ void load_a_raw(uint32_t r[4], const uint8_t* tile, uint32_t sub, uint32_t lane, uint32_t k, uint64_t l2_policy) {
  if (FMT == W_INT4) {
    r[0] = K03_LDW((const uint32_t*)tile + sub * 32u + lane);
  } else if (FMT == W_MXFP8) {
    const unsigned long long q = K03_LDW((const unsigned long long*)tile + sub * 32u + lane);
    r[0] = (uint32_t)q;
    r[1] = (uint32_t)(q >> 32);
  } else {
    const uint32_t* lo = (const uint32_t*)((const uint16_t*)tile + (uint64_t)(lane >> 2) * k + sub * 16u) + (lane & 3u);
    const uint32_t* hi = (const uint32_t*)((const uint16_t*)tile + (uint64_t)((lane >> 2) + 8u) * k + sub * 16u) + (lane & 3u);
    r[0] = K03_LDW(lo);
    r[1] = K03_LDW(hi);
    r[2] = K03_LDW(lo + 4);
    r[3] = K03_LDW(hi + 4);
  }
}

template <int FMT>
__device__ __forceinline__ void raw_to_a(uint32_t a[4], const uint32_t r[4], const uint32_t* lut) {
  if (FMT == W_INT4) {
    a[0] = lut[r[0] & 255u];
    a[1] = lut[(r[0] >> 8) & 255u];
    a[2] = lut[(r[0] >> 16) & 255u];
    a[3] = lut[r[0] >> 24];
  } else if (FMT == W_MXFP8) {
    a[0] = lut[r[0] & 255u] | (lut[(r[0] >> 8) & 255u] << 16);
    a[1] = lut[(r[0] >> 16) & 255u] | (lut[r[0] >> 24] << 16);
    a[2] = lut[r[1] & 255u] | (lut[(r[1] >> 8) & 255u] << 16);
    a[3] = lut[(r[1] >> 16) & 255u] | (lut[r[1] >> 24] << 16);
  } else {
    for (int i = 0; i < 4; i++) a[i] = bf16x2_to_f16x2(r[i]);
  }
}

/* Per-group scales (and INT4 zero points) of the lane's two tile rows. */
template <int FMT>
struct GroupScale {
  float s_lo, s_hi, z_lo, z_hi;
  __device__ __forceinline__ void load(const uint8_t* tile, uint32_t groups, uint32_t g, uint32_t r_lo) {
    if (FMT == W_INT4) {
      const uint16_t* sc = (const uint16_t*)(tile + (uint64_t)groups * 256u) + g * 16u;
      const unsigned long long z = __ldg((const unsigned long long*)(tile + (uint64_t)groups * 288u) + g);
      s_lo = bf16_to_f32(__ldg(sc + r_lo));
      s_hi = bf16_to_f32(__ldg(sc + r_lo + 8u));
      z_lo = (float)((z >> (4u * r_lo)) & 15ull);
      z_hi = (float)((z >> (4u * r_lo + 32u)) & 15ull);
    } else if (FMT == W_MXFP8) {
      const uint8_t* sc = tile + (uint64_t)groups * 512u + g * 16u;
      const uint32_t e_lo = __ldg(sc + r_lo), e_hi = __ldg(sc + r_lo + 8u);
      /* numerics::e8m0_to_f32: 2^(e−127); e = 0 is the subnormal 2^-127, e = 255 NaN. */
      s_lo = e_lo == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e_lo ? e_lo << 23 : 0x00400000u);
      s_hi = e_hi == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e_hi ? e_hi << 23 : 0x00400000u);
      z_lo = z_hi = 0.0f;
    } else {
      s_lo = s_hi = 1.0f;
      z_lo = z_hi = 0.0f;
    }
  }
};

/* One output value through the epilogue into y[row, n]. `v` is the FP32 accumulation. */
__device__ __forceinline__ void store_out(const LinP& p, uint32_t row, uint32_t n, float v) {
  const uint64_t at = (uint64_t)row * p.n + n;
  switch (p.epilogue) {
    case SPK_EPI_NONE:
      ((uint16_t*)p.y)[at] = f32_to_bf16(v);
      break;
    case SPK_EPI_CLAMPED_RELU2_BF16:
      ((uint16_t*)p.y)[at] = f32_to_bf16(clamped_relu2_bf16(round_bf16(v), p.clamp));
      break;
    case SPK_EPI_ADD_BF16:
      ((uint16_t*)p.y)[at] = f32_to_bf16(__fadd_rn(v, bf16_to_f32(p.add[at])));
      break;
    case SPK_EPI_HALF:
      ((uint16_t*)p.y)[at] = f32_to_f16(v);
      break;
    default: /* SPK_EPI_F32 */
      ((float*)p.y)[at] = v;
      break;
  }
}

/* The block's epilogue over `red[rows_local][64]`: plain stores, or the 64-point rotation
 * `H(sign ⊙ v) / 8` (numerics::wht64_rotate) stored as FP16. */
__device__ __forceinline__ void finish_block(const LinP& p, const float* red, uint32_t rows_local, uint32_t row0, uint32_t n0, uint32_t tid, uint32_t nthreads) {
  for (uint32_t idx = tid; idx < rows_local * 64u; idx += nthreads) {
    const uint32_t ml = idx >> 6, nl = idx & 63u;
    const uint32_t row = row0 + ml, n = n0 + nl;
    if (n >= p.n) continue;
    if (p.epilogue == SPK_EPI_WHT64_HALF) {
      const float* v = red + ml * 64u;
      float acc = 0.0f;
      for (uint32_t i = 0; i < 64u; i++) {
        const uint32_t neg = (uint32_t)((p.wht_mask >> i) & 1ull) ^ (uint32_t)(__popc(i & nl) & 1);
        acc += neg ? -v[i] : v[i];
      }
      ((uint16_t*)p.y)[(uint64_t)row * p.n + n] = f32_to_f16(acc * 0.125f);
    } else {
      store_out(p, row, n, red[ml * 64u + nl]);
    }
  }
}

__device__ __forceinline__ uint32_t first_row(const LinP& p) { return p.row_sel == SPK_ROWS_COMMIT ? p.ctl->commit_row : 0u; }

/* A BF16 activation as fixed point: the eight balanced base-16 digits (−8 … 7, as s4 nibbles) of
 * `xi = round(x · 2^(156 − emax))`, where `emax` is the largest biased exponent of the value's
 * 32-column group. The largest value keeps its 8-bit significand in bits 22 … 29, so every value
 * within 2^22 of it is exact and smaller ones round at 2^-30 of it; `|xi| < 2^30` keeps
 * `xi + 0x88888888` inside 32 bits, and the nibbles of that sum, each less 8, are the digits. */
__device__ __forceinline__ uint32_t fixed_digits(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  v = sh >= 31u ? 0u : (sh ? ((v >> (sh - 1u)) + 1u) >> 1 : v);
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

/* digit 2t + 16 · digit 2t+1 of a value's digits. */
__device__ __forceinline__ int digit_pair(uint32_t u, uint32_t t) {
  return ((int)(u << (28u - 8u * t)) >> 28) + 16 * ((int)(u << (24u - 8u * t)) >> 28);
}

constexpr uint32_t kU4Warps = 24;          /* per block; two blocks per SM */
constexpr uint32_t kU4Blocks = 96;
constexpr uint32_t kU4RowsWarps = 24;      /* of a window's kernel (`k_linear_u4_rows`), at most; one block per SM */

/* The codes of a lane's two tile rows in a stored word, a byte each and in column order: row g
 * from nibbles 0, 1, 4, 5 and row g + 8 from nibbles 2, 3, 6, 7 (WEIGHT_FORMAT.md §6.2). */
__device__ __forceinline__ uint32_t u4_codes_lo(uint32_t w) { return (w & 0x000F000Fu) | ((w << 4) & 0x0F000F00u); }
__device__ __forceinline__ uint32_t u4_codes_hi(uint32_t w) { return ((w >> 8) & 0x000F000Fu) | ((w >> 4) & 0x0F000F00u); }

/* ---- the column split ------------------------------------------------------------------------- */

uint32_t decode_smem(int fmt, uint32_t ks, uint32_t m, uint32_t k) {
  return 4u * (256u + 4u * ks * 128u + 512u + (fmt == W_INT4 ? (k / 32u) * 8u : 0u)) + (uint32_t)spk_up((uint64_t)m * k * 2u, 4);
}

/* Column ranges per tile of `k_linear_decode`: enough warps to keep every SM streaming when a matrix
 * has few rows, and no more than leave room for the activations of one row. */
uint32_t decode_ksplit(int fmt, uint32_t hint, uint32_t tiles, uint32_t groups, uint32_t k) {
  uint32_t ks = (hint == 2 || hint == 4 || hint == 8) ? hint : tiles >= 768 ? 1 : tiles >= 384 ? 2 : tiles >= 192 ? 4 : 8;
  while (ks > 1 && (ks > groups || decode_smem(fmt, ks, 1u, k) > kSmemLimit)) ks /= 2;
  return ks;
}

uint32_t u4_smem(uint32_t groups) { return 4u * (groups * 70u + kU4Warps * 80u); }

/* The same for a window (`k_linear_u4_rows`). */
uint32_t u4_rows_smem(uint32_t groups, uint32_t rows, uint32_t warps) {
  return 4u * (((rows + 1u) / 2u) * groups * 64u + rows * groups * 6u + warps * (64u + 16u * rows));
}

/* One activation row over INT4 whose scale and zero-point arrays are whole lines: the 4-bit path. */
bool u4_applies(const LinP& p, uint32_t rows, bool commit) {
  const uint32_t groups = p.k / 32u;
  return (commit || rows == 1u) && groups % 16u == 0u && p.epilogue != SPK_EPI_WHT64_HALF && u4_smem(groups) <= kSmemLimit;
}

/* Column ranges per tile: as many as keep one round within the 2,304 warps the device holds, so
 * that a matrix with few rows still has every warp streaming (M1_NOTES.md §5.2.3). A function of
 * the matrix alone: the ranges are the order of a row's sums, and one row and a window of rows
 * (`k_linear_u4_rows`) have to agree on it. */
uint32_t u4_ksplit(uint32_t tiles, uint32_t groups) {
  for (uint32_t c : {12u, 8u, 6u, 4u, 3u, 2u}) {
    if (c * 4u <= groups && tiles * c <= kU4Blocks * kU4Warps) return c;
  }
  return 1;
}

/* ---- the launch parameters of a call ----------------------------------------------------------- */

LinP linear_params(const SpkLinearArgs* a) {
  LinP p;
  p.w = (const uint8_t*)a->w.dev;
  p.stride = a->w.stride_bytes;
  p.x = (const uint16_t*)a->x;
  p.y = a->y;
  p.add = (const uint16_t*)a->add;
  p.ctl = a->ctl;
  p.wht_mask = a->wht_sign_mask;
  p.clamp = a->clamp == 0.0f ? 16.0f : a->clamp;
  p.n = a->w.n;
  p.k = a->w.k;
  p.m = a->rows;
  p.epilogue = a->epilogue;
  p.row_sel = a->row_sel;
  p.ksplit = 1;
  p.rounds = 1;
  p.slab = 1;
  return p;
}

/* Rows [r, r + m) of a call's. */
SpkLinearArgs linear_rows(const SpkLinearArgs& a, uint32_t r, uint32_t m) {
  SpkLinearArgs q = a;
  q.rows = m;
  q.x = (const uint8_t*)a.x + (uint64_t)r * a.w.k * 2u;
  q.y = (uint8_t*)a.y + (uint64_t)r * a.w.n * (a.epilogue == SPK_EPI_F32 ? 4u : 2u);
  q.add = a.add ? (const uint8_t*)a.add + (uint64_t)r * a.w.n * 2u : nullptr;
  return q;
}

}  // namespace

/* ---- the rows of a step program over several slots (k03_batch.cu) --------------------------------- */

/* Whether the batch kernels take the call: tiles, more rows than the kernels of k03_linear.cu
 * serve in one launch over this matrix, and no more than SPK_STEP_ROWS. */
bool spk_linear_batch_takes(const SpkLinearArgs* a);
/* `first`: the call is the stream's first matrix behind a fork and leaves SMs to the side. */
SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs* a, bool first);

/* K04 on the FP8 tensor core (k04_fp8.cu): whether a prefill call asks for it and is one it covers, and the call. */
bool spk_linear_fp8_takes(const SpkLinearArgs* a);
SpkStatus spk_linear_fp8(SpkRt* rt, const SpkLinearArgs* a);

#endif /* SPARKPLUG_K03_LINEAR_CUH */

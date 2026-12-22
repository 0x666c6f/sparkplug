/* K03 linear_decode / K04 linear_prefill — y[m] = W · x[m] with an epilogue (CUDA_KERNELS.md K03, K04).
 *
 * Tile formats (INT4G32_T16, MXFP8_T16) go through `mma.m16n8k16`: the tile order of
 * WEIGHT_FORMAT.md §6.2 makes a lane's load its A fragment, so weights are dequantised in registers
 * and never pass through shared memory. Per 32-column group the FP32 partial sum of exact integer
 * (INT4) or E4M3 (MXFP8) operands is scaled once: `total += scale[row, g] · group_acc`.
 *
 * INT4 zero points are folded out of the inner loop: Σ (code − zp)·x = Σ code·x − zp·Σ x, with the
 * per-group Σ x staged next to the activations. The A fragment is then a plain byte → FP16-pair
 * table lookup (1 KiB, built in the block).
 *
 * Decode (M ≤ 8, weight-stationary): a block owns 4 tiles (64 output rows) × `ksplit` column ranges,
 * one warp each; the activations of all M rows are staged once as FP16. The 64 outputs per row are
 * reduced in shared memory, which is also where the WHT64 epilogue runs.
 *
 * Decode of one row over INT4 (the c1 hot path: 1.7 GB of the 3.07 GB a step streams, and the full
 * head) goes through the 4-bit integer tensor core instead, `k_linear_u4`: a lane's weight word is
 * its A operand as stored — no table, no dequantisation — and the activations are the B operand as
 * eight balanced base-16 digits of a 30-bit fixed-point value per 32-column group, so the integer
 * dot products are exact. What bounds that kernel is the memory system, which serves a warp one
 * 128-byte line per ~190 ns whatever the load width and charges a partial line like a full one
 * (M1_NOTES.md, "what a warp can stream"): it reads full lines only, splits tiles into column
 * ranges until ~2,300 warps stream, and stages the activations in less time than its first lines
 * take to arrive. A decode window of 2 … 4 rows (the sampled token and its drafts) over such a
 * matrix takes `k_linear_u4_rows`, which gives every row the bits it has alone.
 *
 * Prefill (M > 8) is a blocked GEMM on the BF16 tensor core, `k_linear_gemm`: a block owns 24 tiles
 * (one per warp) × 96 activation rows. The activations of a 256-column window sit in shared memory
 * as B fragments, the BF16 words as stored; a warp turns each weight line into an A fragment of
 * exact operands — INT4 codes less their zero point through a [zero point][byte] table, E4M3 codes
 * through a byte table, raw BF16 as it is — and runs it against the block's 12 batches of 8 rows,
 * so a weight line read once feeds 12 MMAs and an activation line 24 tiles. The accumulators stay in
 * registers for the whole of K; what the block reads again and again (its activation slab, its
 * tile group) is kept in L2 by the grid order (M1_NOTES.md §5.4).
 */
#include "common.cuh"

#ifndef SPK_L2HINT_K03
#define SPK_L2HINT_K03 2 /* spk_ld_weight: the decode kernels' weight words (common.cuh); G-L2, M2_NOTES.md §9 */
#endif
#define K03_LDW(ptr) spk_ld_weight<SPK_L2HINT_K03>(ptr)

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
 * BF16 matrix. */
template <int FMT>
__device__ __forceinline__ void load_a_raw(uint32_t r[4], const uint8_t* tile, uint32_t sub, uint32_t lane, uint32_t k) {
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

/* ---- decode: M ≤ 8, weight-stationary ---------------------------------------------------------- */

/* Shared memory, in 4-byte words: lut[256] | part[4·KS·128] | red[8·64] | sx[G·8] (INT4) | xs (FP16 [M][K]). */
template <int FMT>
__global__ void __launch_bounds__(1024) k_linear_decode(LinP p) {
  extern __shared__ uint32_t smem[];
  const uint32_t KS = p.ksplit, nthreads = blockDim.x, tid = threadIdx.x;
  const uint32_t G = p.k / 32u, M = p.m;
  uint32_t* lut = smem;
  float* part = (float*)(lut + 256);
  float* red = part + 4u * KS * 128u;
  float* sx = red + 512;
  uint16_t* xs = (uint16_t*)(sx + (FMT == W_INT4 ? G * 8u : 0u));
  /* Before the wait for the activations: the tables, and this warp's share of its tile into L2. */
  build_lut<FMT>(lut, tid, nthreads);
  {
    const uint32_t wt = blockIdx.x * 4u + (tid >> 5) / KS, wk = (tid >> 5) % KS;
    if (wt < p.n / 16u) spk_prefetch_l2(p.w + (uint64_t)wt * p.stride + (uint64_t)p.stride * wk / KS, p.stride / KS, tid & 31u, 32u);
  }
  spk_pdl_entry();
  const uint32_t row0 = first_row(p);
  const uint16_t* x = p.x + (uint64_t)row0 * p.k;
  for (uint32_t i = tid; i < M * p.k; i += nthreads) xs[i] = f32_to_f16(bf16_to_f32(x[i]));
  if (FMT == W_INT4) {
    /* Σ x per (group, row), from the FP16 values the tensor core will see. */
    for (uint32_t i = tid; i < G * 8u; i += nthreads) {
      const uint32_t g = i >> 3, m = i & 7u;
      float s = 0.0f;
      if (m < M) {
        const uint16_t* xr = x + (uint64_t)m * p.k + g * 32u;
        for (uint32_t c = 0; c < 32u; c++) s += f16_to_f32(f32_to_f16(bf16_to_f32(xr[c])));
      }
      sx[i] = s;
    }
  }
  __syncthreads();

  const uint32_t warp = tid >> 5, lane = tid & 31u;
  const uint32_t tl = warp / KS, kp = warp % KS;
  const uint32_t t = blockIdx.x * 4u + tl;
  const uint32_t tq = lane & 3u, r_lo = lane >> 2;
  float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (t < p.n / 16u) {
    const uint8_t* tile = p.w + (uint64_t)t * p.stride;
    const uint32_t g0 = kp * G / KS, g1 = (kp + 1u) * G / KS;
    const uint32_t mb = lane >> 2;                       /* the activation row of this lane's B fragment */
    const uint32_t bmask = mb < M ? 0xFFFFFFFFu : 0u;
    const uint32_t* xb = (const uint32_t*)(xs + (uint64_t)(mb < M ? mb : 0u) * p.k) + tq;
    /* Four groups at a time: their weight and scale loads are all in flight before the first
     * MMA (one group at a time, a warp waited for a memory round trip per group). The groups
     * still join `tot` in order. */
    for (uint32_t gb = g0; gb < g1; gb += 4u) {
    uint32_t rq[4][2][4];
    GroupScale<FMT> gq[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
      if (gb + j < g1) {
        load_a_raw<FMT>(rq[j][0], tile, 2u * (gb + j), lane, p.k);
        load_a_raw<FMT>(rq[j][1], tile, 2u * (gb + j) + 1u, lane, p.k);
        gq[j].load(tile, G, gb + j, r_lo);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
      if (gb + j >= g1) break;
      const uint32_t g = gb + j;
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      uint32_t a[4], b[2];
      raw_to_a<FMT>(a, rq[j][0], lut);
      b[0] = xb[g * 16u] & bmask;
      b[1] = xb[g * 16u + 4u] & bmask;
      mma_m16n8k16(c, a, b);
      raw_to_a<FMT>(a, rq[j][1], lut);
      b[0] = xb[g * 16u + 8u] & bmask;
      b[1] = xb[g * 16u + 12u] & bmask;
      mma_m16n8k16(c, a, b);
      const GroupScale<FMT>& gs = gq[j];
      if (FMT == W_INT4) {
        const float sx0 = sx[g * 8u + 2u * tq], sx1 = sx[g * 8u + 2u * tq + 1u];
        tot[0] += gs.s_lo * (c[0] - gs.z_lo * sx0);
        tot[1] += gs.s_lo * (c[1] - gs.z_lo * sx1);
        tot[2] += gs.s_hi * (c[2] - gs.z_hi * sx0);
        tot[3] += gs.s_hi * (c[3] - gs.z_hi * sx1);
      } else {
        tot[0] += gs.s_lo * c[0];
        tot[1] += gs.s_lo * c[1];
        tot[2] += gs.s_hi * c[2];
        tot[3] += gs.s_hi * c[3];
      }
    }
    }
  }
  float* mine = part + (tl * KS + kp) * 128u + lane * 4u;
  mine[0] = tot[0];
  mine[1] = tot[1];
  mine[2] = tot[2];
  mine[3] = tot[3];
  __syncthreads();
  /* Sum the column ranges: element (row r of tile tl, activation row m) sits in lane 4(r%8) + m/2,
   * slot 2(r/8) + m%2 of each of the tile's warps. */
  for (uint32_t idx = tid; idx < M * 64u; idx += nthreads) {
    const uint32_t m = idx >> 6, nl = idx & 63u, r = nl & 15u;
    const float* src = part + (nl >> 4) * KS * 128u + (4u * (r & 7u) + (m >> 1)) * 4u + 2u * (r >> 3) + (m & 1u);
    float v = 0.0f;
    for (uint32_t k = 0; k < KS; k++) v += src[k * 128u];
    red[idx] = v;
  }
  __syncthreads();
  finish_block(p, red, M, row0, blockIdx.x * 64u, tid, nthreads);
}

/* ---- decode of one row over INT4: the 4-bit tensor core ----------------------------------------- */

/* D(16×8, s32) = A(16×64, u4) · B(64×8, s4). Fragment maps (lane l, g = l/4, t = l%4; a register
 * holds 8 nibbles, nibble i in bits 4i … 4i+3):
 *   A: a0, a1 = rows g, g + 8 at k-slots 8t + i; a2, a3 = the same rows at k-slots 32 + 8t + i
 *   B: b0 = k-slots 8t + i, b1 = k-slots 32 + 8t + i; column g
 *   D: d[0], d[1] = row g, columns 2t, 2t + 1; d[2], d[3] = row g + 8, same columns */
__device__ __forceinline__ void mma_m16n8k64_u4s4(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const int zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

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

/* y[n] = Σ_g scale[n,g] · Σ_c (code[n,c] − zp[n,g]) · x[c] for one activation row.
 *
 * The stored word of lane (g, t) in a k-step holds the codes of rows g and g + 8 interleaved in
 * pairs: nibbles 0, 1, 4, 5 are row g at columns 2t, 2t+1, 8+2t, 9+2t and nibbles 2, 3, 6, 7 are
 * row g + 8 at the same columns (WEIGHT_FORMAT.md §6.2). Used as the A register of row g, and
 * shifted right by 8 as the A register of row g + 8, the word is the operand as it is, provided
 * B is zero in k-slots 2, 3, 6, 7 — which is how the digits are staged. One MMA is a whole group
 * (16 rows × 32 columns) against the 8 digits: lane (g, t) receives the dot products with digits
 * 2t and 2t + 1 for rows g and g + 8.
 *
 * Zero points fold out as Σ (code − zp)·x = Σ code·x − zp·Σ x, per digit pair, in exact integers.
 * Per group and lane the scaled integer joins an FP32 total; the four digit pairs of a row meet
 * once per tile.
 *
 * The fixed point is per 32-column group: a group's digits, its Σ x per digit pair and its
 * exponent depend on its own 32 activations only, so the eight threads that own a group stage it
 * between themselves and the block needs one barrier before the first MMA. The staging takes
 * less time than the warp's first weight lines, which are requested before it starts (M1_NOTES.md
 * §5.2.9). The group's exponent is applied in two factors, either of which is a normal number for
 * every exponent: one to the scale, the other (with the weight 256^t of the lane's digit pair) to
 * the integer, so that a group's term has its true magnitude before it is added and results in
 * the subnormal range lose nothing early. A non-finite activation makes its group, and so every
 * output, NaN, as it does in FP32.
 *
 * A block owns `W / KS` tiles per round, each cut into KS column ranges, one warp per range; the
 * ranges of a tile are summed in shared memory. Every global load is a full 128-byte line: a
 * warp's code words of a k-step, the scales of 4 groups, the zero points of 16 — the last two
 * reach their lanes through a per-warp scratch. A range may start inside a scale or zero-point
 * line; the warp then reads that line with its neighbour.
 *
 * Shared memory, in 4-byte words: bst[G·64] | sd[G·4] | fe[G·2] | scr[W·64] | part[W·16]. */
__global__ void __launch_bounds__(kU4Warps * 32, 2) k_linear_u4(LinP p) {
  extern __shared__ uint32_t smem[];
  const uint32_t G = p.k / 32u, KS = p.ksplit, nthreads = blockDim.x, W = nthreads >> 5;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, gid = lane >> 2, t = lane & 3u;
  uint32_t* bst = smem;
  int* sd = (int*)(bst + G * 64u);
  float* fe = (float*)(sd + G * 4u);
  uint32_t* scr = (uint32_t*)(fe + G * 2u) + warp * 64u;   /* [0, 32): a line of scales; [32, 64): a line of zero points */
  float* part = (float*)(fe + G * 2u) + W * 64u;
  const uint32_t tiles = p.n / 16u, TPR = W / KS, tloc = warp / KS;
  const uint32_t g0 = ((warp % KS) * G) / KS, g1 = ((warp % KS + 1u) * G) / KS;
  const uint32_t per_round = gridDim.x * TPR;

  /* The warp's first lines are on their way while the block stages the activations. */
  uint32_t n0 = 0, n1 = 0, nsc = 0, nzp = 0;
  uint32_t tile = blockIdx.x * TPR + tloc;
#define U4_PRELOAD()                                                                    \
  if (tile < tiles) {                                                                   \
    const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;     \
    n0 = K03_LDW(tw + (2u * g0) * 32u);                                                   \
    n1 = K03_LDW(tw + (2u * g0 + 1u) * 32u);                                              \
    nsc = K03_LDW(tw + G * 64u + (g0 >> 2) * 32u);                                        \
    nzp = K03_LDW(tw + G * 72u + (g0 >> 4) * 32u);                                        \
  }
  U4_PRELOAD();
  /* Weights are no kernel's output: the first lines are requested before the wait for the grid
   * that wrote the activations (common.cuh, programmatic dependent launch). */
  spk_pdl_entry();
  const uint32_t row0 = first_row(p);
  const uint16_t* x = p.x + (uint64_t)row0 * p.k;

  /* Staging. Thread i owns columns 2tt, 2tt+1, 8+2tt, 9+2tt of k-step S = i / 4; the eight
   * threads of a group are neighbours in a warp (the block size is a multiple of 8). The B
   * operand of k-step S and lane (d, tt) is digit d of those four columns in nibbles 0, 1, 4, 5. */
  for (uint32_t i = tid; i < 8u * G; i += nthreads) {
    const uint32_t S = i >> 2, tt = i & 3u, g = S >> 1;
    const uint32_t* xw = (const uint32_t*)(x + S * 16u) + tt;
    const uint32_t p0 = xw[0], p1 = xw[4];
    uint32_t mx = max(max(p0 & 0x7FFFu, (p0 >> 16) & 0x7FFFu), max(p1 & 0x7FFFu, (p1 >> 16) & 0x7FFFu));
    for (int o = 1; o < 8; o <<= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const uint32_t emax = max(mx >> 7, 1u);
    const uint32_t u0 = fixed_digits(p0 & 0xFFFFu, emax), u1 = fixed_digits(p0 >> 16, emax);
    const uint32_t u2 = fixed_digits(p1 & 0xFFFFu, emax), u3 = fixed_digits(p1 >> 16, emax);
    for (uint32_t d = 0; d < 8u; d++) {
      const uint32_t s = 4u * d;
      bst[S * 32u + 4u * d + tt] = ((u0 >> s) & 15u) | (((u1 >> s) & 15u) << 4) | (((u2 >> s) & 15u) << 16) | (((u3 >> s) & 15u) << 20);
    }
    /* sd[g][j] = Σ over the group's columns of (digit 2j + 16 · digit 2j+1): |pair| ≤ 136, so the
     * sum of 32 fits a 16-bit field biased by 8,192 (1,024 per thread). */
    uint32_t a01, a23;
    {
      const int s0 = digit_pair(u0, 0) + digit_pair(u1, 0) + digit_pair(u2, 0) + digit_pair(u3, 0);
      const int s1 = digit_pair(u0, 1) + digit_pair(u1, 1) + digit_pair(u2, 1) + digit_pair(u3, 1);
      const int s2 = digit_pair(u0, 2) + digit_pair(u1, 2) + digit_pair(u2, 2) + digit_pair(u3, 2);
      const int s3 = digit_pair(u0, 3) + digit_pair(u1, 3) + digit_pair(u2, 3) + digit_pair(u3, 3);
      a01 = (uint32_t)(s0 + 1024) | ((uint32_t)(s1 + 1024) << 16);
      a23 = (uint32_t)(s2 + 1024) | ((uint32_t)(s3 + 1024) << 16);
    }
    for (int o = 1; o < 8; o <<= 1) {
      a01 += __shfl_xor_sync(0xFFFFFFFFu, a01, o);
      a23 += __shfl_xor_sync(0xFFFFFFFFu, a23, o);
    }
    if ((i & 7u) == 0u) {
      sd[g * 4u] = (int)(a01 & 0xFFFFu) - 8192;
      sd[g * 4u + 1u] = (int)(a01 >> 16) - 8192;
      sd[g * 4u + 2u] = (int)(a23 & 0xFFFFu) - 8192;
      sd[g * 4u + 3u] = (int)(a23 >> 16) - 8192;
      /* x = xi · 2^(emax − 156), in two factors. */
      const int ea = ((int)emax - 156) / 2, eb = ((int)emax - 156) - ea;
      fe[g * 2u] = (mx >> 7) == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float((uint32_t)(127 + ea) << 23);
      fe[g * 2u + 1u] = __uint_as_float((uint32_t)(127 + eb) << 23);
    }
  }
  __syncthreads();

  const uint32_t zsh = 4u * gid;
  const uint32_t tbits = t << 26;                                /* digit pair t weighs 256^t = 2^(8t) */
  const uint16_t* scl = (const uint16_t*)scr + gid;

  for (uint32_t r = 0; r < p.rounds; r++) {
    if (tile < tiles) {
      const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;
      float tl = 0.0f, th = 0.0f;
      for (uint32_t g = g0; g < g1; g++) {
        if (g == g0 || (g & 3u) == 0u) {
          scr[lane] = nsc;
          const uint32_t nl = (g >> 2) + 1u;
          if (nl * 4u < g1) nsc = K03_LDW(tw + G * 64u + nl * 32u);
        }
        if (g == g0 || (g & 15u) == 0u) {
          scr[32u + lane] = nzp;
          const uint32_t nl = (g >> 4) + 1u;
          if (nl * 16u < g1) nzp = K03_LDW(tw + G * 72u + nl * 32u);
        }
        const uint32_t w0 = n0, w1 = n1;
        if (g + 1u < g1) {
          n0 = K03_LDW(tw + (2u * g + 2u) * 32u);
          n1 = K03_LDW(tw + (2u * g + 3u) * 32u);
        }
        int d[4];
        mma_m16n8k64_u4s4(d, w0, w0 >> 8, w1, w1 >> 8, bst[(2u * g) * 32u + lane], bst[(2u * g + 1u) * 32u + lane]);
        const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
        const int zl = (int)((zw[0] >> zsh) & 15u), zh = (int)((zw[1] >> zsh) & 15u);
        const int s = sd[g * 4u + t];
        const float fa = fe[g * 2u], fb = __uint_as_float(__float_as_uint(fe[g * 2u + 1u]) + tbits);
        const int il = d[0] + 16 * d[1] - zl * s, ih = d[2] + 16 * d[3] - zh * s;
        const float sl = bf16_to_f32(scl[(g & 3u) * 16u]), sh = bf16_to_f32(scl[(g & 3u) * 16u + 8u]);
        tl = fmaf(sl * fa, (float)il * fb, tl);
        th = fmaf(sh * fa, (float)ih * fb, th);
      }
      tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 1);
      th += __shfl_xor_sync(0xFFFFFFFFu, th, 1);
      tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 2);
      th += __shfl_xor_sync(0xFFFFFFFFu, th, 2);
      if (t == 0) {
        part[warp * 16u + gid] = tl;
        part[warp * 16u + gid + 8u] = th;
      }
    }
    tile += per_round;
    if (r + 1u < p.rounds) U4_PRELOAD();
    __syncthreads();
    if (tid < TPR * 16u) {
      const uint32_t tl2 = tid >> 4, row = tid & 15u;
      const uint32_t tile2 = (r * gridDim.x + blockIdx.x) * TPR + tl2;
      if (tile2 < tiles) {
        float v = 0.0f;
        for (uint32_t k = 0; k < KS; k++) v += part[(tl2 * KS + k) * 16u + row];
        store_out(p, row0, tile2 * 16u + row, v);
      }
    }
    __syncthreads();
  }
#undef U4_PRELOAD
}

/* ---- decode of a window over INT4: the rows of the sampled token and its drafts ------------------ */

constexpr uint32_t kU4RowsWarps = 24;      /* per block, at most; one block per SM */
constexpr uint32_t kU4RowsBlocks = 48;
constexpr uint32_t kU4RowsAhead = 200;     /* code lines a warp requests into L2 before the PDL wait */
constexpr uint32_t kU4MaxRows = 4;         /* 1 + K */

/* D(16×8, s32) = A(16×32, u8) · B(32×8, s8). Fragment maps (lane l, g = l/4, t = l%4; a register
 * holds 4 bytes, byte i in bits 8i … 8i+7):
 *   A: a0, a1 = rows g, g + 8 at k-slots 4t + i; a2, a3 = the same rows at k-slots 16 + 4t + i
 *   B: b0 = k-slots 4t + i, b1 = k-slots 16 + 4t + i; column g
 *   D: d[0], d[1] = row g, columns 2t, 2t + 1; d[2], d[3] = row g + 8, same columns */
__device__ __forceinline__ void mma_m16n8k32_u8s8(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const int zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

/* The codes of a lane's two tile rows in a stored word, a byte each and in column order: row g
 * from nibbles 0, 1, 4, 5 and row g + 8 from nibbles 2, 3, 6, 7 (WEIGHT_FORMAT.md §6.2). */
__device__ __forceinline__ uint32_t u4_codes_lo(uint32_t w) { return (w & 0x000F000Fu) | ((w << 4) & 0x0F000F00u); }
__device__ __forceinline__ uint32_t u4_codes_hi(uint32_t w) { return ((w >> 8) & 0x000F000Fu) | ((w >> 4) & 0x0F000F00u); }

/* `k_linear_u4` over the R rows of a decode window, with the weights streamed once.
 *
 * Every row comes out bit for bit as `k_linear_u4` computes it alone — that is what lets a window
 * of 1 + K rows verify drafts against the tokens K = 0 would have emitted (G-X1; the FP16 path the
 * window took before rounds differently). Per row the arithmetic is that kernel's, operation for
 * operation: the same fixed point per 32-column group, the same exact integers, the same fused FP32
 * accumulation over a warp's groups in order, the same lane reduction, and the same sum over the
 * column ranges of a tile. The column split `KS` is a function of the matrix alone (`u4_ksplit`),
 * so the ranges are the same too. `tests/linear.rs` holds the two kernels to bitwise equality.
 *
 * What differs is where the integers come from. The 4-bit tensor core serves one activation row
 * per MMA (its eight B columns are a row's eight digits), and on this device it is slow: 13.7 ns
 * per warp and MMA with every SM busy, against 1.2 ns for the 8-bit one (M2_NOTES.md §6) — a
 * window of three rows over it is bound by the tensor core, not by memory. So the integers of a
 * window come from `mma.m16n8k32` (u8 · s8):
 *
 *   A   a lane's stored word, its two rows' codes spread to a byte each (`u4_codes_lo`, `_hi`).
 *   B   an activation's four digit pairs, each plus 8. A pair `digit 2t + 16 · digit 2t+1` is
 *       −136 … 119; eight more is a signed byte, and the four of them are the bytes of
 *       `fixed_digits(x) ^ 0x08080808`.
 *   D   lane (g, t) owns columns 2t and 2t + 1: pair t of rows 2q and 2q + 1 in MMA q, so one MMA
 *       serves two rows. A column of ones stands where the window has no row 2q + 1 (an MMA of
 *       ones alone when R is even) and returns Σ code of the group, which takes the bias out:
 *       Σ code · pair = D − 8 · Σ code.
 *
 * That integer is `d[0] + 16 · d[1]` of `k_linear_u4`, and from there on the code is that kernel's.
 *
 * The staging is 64 words per group and staged MMA, which half an SM's shared memory does not
 * hold at three rows, so the grid is one block per SM, of at most kU4RowsWarps warps — 1,152
 * streaming warps instead of 2,304 — and a warp asks for its first round's code lines in L2 before
 * it waits for the kernel ahead (PDL): it consumes them at the latency of L2, not of memory.
 *
 * Shared memory, in 4-byte words, NS = ⌈R/2⌉ staged MMAs:
 * bst[NS][2G][32] | sd[R][G·4] | fe[R][G·2] | scr[W·64] | part[W][R][16]. */
template <int R>
__global__ void __launch_bounds__(kU4RowsWarps * 32, 1) k_linear_u4_rows(LinP p) {
  constexpr uint32_t NS = ((uint32_t)R + 1u) / 2u;
  extern __shared__ uint32_t smem[];
  const uint32_t G = p.k / 32u, KS = p.ksplit, nthreads = blockDim.x, W = nthreads >> 5;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, gid = lane >> 2, t = lane & 3u;
  uint32_t* bst = smem;
  int* sd = (int*)(smem + NS * G * 64u);
  float* fe = (float*)(sd + (uint32_t)R * G * 4u);
  uint32_t* scr = (uint32_t*)(fe + (uint32_t)R * G * 2u) + warp * 64u;
  float* part = (float*)(fe + (uint32_t)R * G * 2u) + W * 64u;
  const uint32_t tiles = p.n / 16u, TPR = W / KS, tloc = warp / KS;
  const bool mine = tloc < TPR;
  const uint32_t g0 = ((warp % KS) * G) / KS, g1 = ((warp % KS + 1u) * G) / KS;
  const uint32_t per_round = gridDim.x * TPR;

  uint32_t n0 = 0, n1 = 0, nsc = 0, nzp = 0;
  uint32_t tile = blockIdx.x * TPR + tloc;
#define U4_PRELOAD()                                                                    \
  if (mine && tile < tiles) {                                                           \
    const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;     \
    n0 = K03_LDW(tw + (2u * g0) * 32u);                                                   \
    n1 = K03_LDW(tw + (2u * g0 + 1u) * 32u);                                              \
    nsc = K03_LDW(tw + G * 64u + (g0 >> 2) * 32u);                                        \
    nzp = K03_LDW(tw + G * 72u + (g0 >> 4) * 32u);                                        \
  }
  U4_PRELOAD();
  if (mine && tile < tiles) {
    const uint8_t* cw = p.w + (uint64_t)tile * p.stride;
    const uint32_t l0 = 2u * g0 + 2u, l1 = min(2u * g1, l0 + kU4RowsAhead);
    for (uint32_t l = l0 + lane; l < l1; l += 32u) asm volatile("prefetch.global.L2 [%0];" ::"l"(cw + (uint64_t)l * 128u));
  }
  spk_pdl_entry();
  const uint32_t row0 = first_row(p);
  const uint16_t* x = p.x + (uint64_t)row0 * p.k;

  /* Staging, a row after the other: `k_linear_u4`'s fixed point, with thread i of a row owning the
   * same four columns of k-step S = i / 4. 8·G is a multiple of 128, so the eight threads of a
   * group are neighbours in a warp for every row. The thread's B words of k-step S go to MMA
   * m / 2: lane (2j + m % 2, tt) holds digit pair j of its four columns. */
  for (uint32_t i = tid; i < 8u * G * (uint32_t)R; i += nthreads) {
    const uint32_t m = i / (8u * G), ii = i - m * (8u * G);
    const uint32_t S = ii >> 2, tt = ii & 3u, g = S >> 1;
    const uint32_t* xw = (const uint32_t*)(x + (uint64_t)m * p.k + S * 16u) + tt;
    const uint32_t p0 = xw[0], p1 = xw[4];
    uint32_t mx = max(max(p0 & 0x7FFFu, (p0 >> 16) & 0x7FFFu), max(p1 & 0x7FFFu, (p1 >> 16) & 0x7FFFu));
    for (int o = 1; o < 8; o <<= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const uint32_t emax = max(mx >> 7, 1u);
    const uint32_t u0 = fixed_digits(p0 & 0xFFFFu, emax), u1 = fixed_digits(p0 >> 16, emax);
    const uint32_t u2 = fixed_digits(p1 & 0xFFFFu, emax), u3 = fixed_digits(p1 >> 16, emax);
    uint32_t* bs = bst + (uint64_t)((m >> 1) * 2u * G + S) * 32u + 4u * (m & 1u) + tt;
    const uint32_t v0 = u0 ^ 0x08080808u, v1 = u1 ^ 0x08080808u, v2 = u2 ^ 0x08080808u, v3 = u3 ^ 0x08080808u;
    for (uint32_t j = 0; j < 4u; j++) {
      const uint32_t s = 8u * j;
      bs[8u * j] = ((v0 >> s) & 255u) | (((v1 >> s) & 255u) << 8) | (((v2 >> s) & 255u) << 16) | (((v3 >> s) & 255u) << 24);
      /* The last row of an odd window has no partner: ones in its place. */
      if ((R & 1) != 0 && m == (uint32_t)R - 1u) bs[8u * j + 4u] = 0x01010101u;
    }
    uint32_t a01, a23;
    {
      const int s0 = digit_pair(u0, 0) + digit_pair(u1, 0) + digit_pair(u2, 0) + digit_pair(u3, 0);
      const int s1 = digit_pair(u0, 1) + digit_pair(u1, 1) + digit_pair(u2, 1) + digit_pair(u3, 1);
      const int s2 = digit_pair(u0, 2) + digit_pair(u1, 2) + digit_pair(u2, 2) + digit_pair(u3, 2);
      const int s3 = digit_pair(u0, 3) + digit_pair(u1, 3) + digit_pair(u2, 3) + digit_pair(u3, 3);
      a01 = (uint32_t)(s0 + 1024) | ((uint32_t)(s1 + 1024) << 16);
      a23 = (uint32_t)(s2 + 1024) | ((uint32_t)(s3 + 1024) << 16);
    }
    for (int o = 1; o < 8; o <<= 1) {
      a01 += __shfl_xor_sync(0xFFFFFFFFu, a01, o);
      a23 += __shfl_xor_sync(0xFFFFFFFFu, a23, o);
    }
    if ((ii & 7u) == 0u) {
      int* sg = sd + (uint64_t)(m * G + g) * 4u;
      float* fg = fe + (uint64_t)(m * G + g) * 2u;
      sg[0] = (int)(a01 & 0xFFFFu) - 8192;
      sg[1] = (int)(a01 >> 16) - 8192;
      sg[2] = (int)(a23 & 0xFFFFu) - 8192;
      sg[3] = (int)(a23 >> 16) - 8192;
      const int ea = ((int)emax - 156) / 2, eb = ((int)emax - 156) - ea;
      fg[0] = (mx >> 7) == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float((uint32_t)(127 + ea) << 23);
      fg[1] = __uint_as_float((uint32_t)(127 + eb) << 23);
    }
  }
  __syncthreads();

  const uint32_t zsh = 4u * gid;
  const uint32_t tbits = t << 26;
  const uint16_t* scl = (const uint16_t*)scr + gid;

  for (uint32_t r = 0; r < p.rounds; r++) {
    if (mine && tile < tiles) {
      const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;
      float tl[R], th[R];
#pragma unroll
      for (int m = 0; m < R; m++) tl[m] = th[m] = 0.0f;
      for (uint32_t g = g0; g < g1; g++) {
        if (g == g0 || (g & 3u) == 0u) {
          scr[lane] = nsc;
          const uint32_t nl = (g >> 2) + 1u;
          if (nl * 4u < g1) nsc = K03_LDW(tw + G * 64u + nl * 32u);
        }
        if (g == g0 || (g & 15u) == 0u) {
          scr[32u + lane] = nzp;
          const uint32_t nl = (g >> 4) + 1u;
          if (nl * 16u < g1) nzp = K03_LDW(tw + G * 72u + nl * 32u);
        }
        const uint32_t w0 = n0, w1 = n1;
        if (g + 1u < g1) {
          n0 = K03_LDW(tw + (2u * g + 2u) * 32u);
          n1 = K03_LDW(tw + (2u * g + 3u) * 32u);
        }
        const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
        const int zl = (int)((zw[0] >> zsh) & 15u), zh = (int)((zw[1] >> zsh) & 15u);
        const float sl = bf16_to_f32(scl[(g & 3u) * 16u]), sh = bf16_to_f32(scl[(g & 3u) * 16u + 8u]);
        const uint32_t a0 = u4_codes_lo(w0), a1 = u4_codes_hi(w0), a2 = u4_codes_lo(w1), a3 = u4_codes_hi(w1);
        int d[NS + 1u][4];
#pragma unroll
        for (uint32_t q = 0; q < NS; q++) {
          const uint32_t* bs = bst + (uint64_t)(q * 2u * G + 2u * g) * 32u + lane;
          mma_m16n8k32_u8s8(d[q], a0, a1, a2, a3, bs[0], bs[32]);
        }
        /* 8 · Σ code of the lane's two tile rows over the group: the bias of the digit pairs. */
        int kl, kh;
        if constexpr ((R & 1) != 0) {
          kl = 8 * d[NS - 1u][1];
          kh = 8 * d[NS - 1u][3];
        } else {
          mma_m16n8k32_u8s8(d[NS], a0, a1, a2, a3, 0x01010101u, 0x01010101u);
          kl = 8 * d[NS][0];
          kh = 8 * d[NS][2];
        }
#pragma unroll
        for (int m = 0; m < R; m++) {
          const uint32_t mg = (uint32_t)m * G + g;
          const int s = sd[mg * 4u + t];
          const float fa = fe[mg * 2u], fb = __uint_as_float(__float_as_uint(fe[mg * 2u + 1u]) + tbits);
          const int il = d[m >> 1][m & 1] - kl - zl * s, ih = d[m >> 1][2 + (m & 1)] - kh - zh * s;
          tl[m] = fmaf(sl * fa, (float)il * fb, tl[m]);
          th[m] = fmaf(sh * fa, (float)ih * fb, th[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < R; m++) {
        float a = tl[m], b = th[m];
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, 1);
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, 2);
        if (t == 0) {
          part[(warp * (uint32_t)R + (uint32_t)m) * 16u + gid] = a;
          part[(warp * (uint32_t)R + (uint32_t)m) * 16u + gid + 8u] = b;
        }
      }
    }
    tile += per_round;
    if (r + 1u < p.rounds) U4_PRELOAD();
    __syncthreads();
    for (uint32_t idx = tid; idx < TPR * 16u * (uint32_t)R; idx += nthreads) {
      const uint32_t m = idx / (TPR * 16u), rem = idx - m * (TPR * 16u);
      const uint32_t tl2 = rem >> 4, row = rem & 15u;
      const uint32_t tile2 = (r * gridDim.x + blockIdx.x) * TPR + tl2;
      if (tile2 < tiles) {
        float v = 0.0f;
        for (uint32_t k = 0; k < KS; k++) v += part[((tl2 * KS + k) * (uint32_t)R + m) * 16u + row];
        store_out(p, row0 + m, tile2 * 16u + row, v);
      }
    }
    __syncthreads();
  }
#undef U4_PRELOAD
}

/* RAW_BF16 weights, M ≤ 8: a block owns 64 output rows, a warp 8 of them in turn; FP32 throughout. */
__global__ void __launch_bounds__(256) k_linear_decode_bf16(LinP p) {
  spk_pdl_entry();
  __shared__ float red[512];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, M = p.m;
  const uint32_t row0 = first_row(p);
  const uint16_t* x = p.x + (uint64_t)row0 * p.k;
  for (uint32_t i = 0; i < 8u; i++) {
    const uint32_t nl = warp * 8u + i, n = blockIdx.x * 64u + nl;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (n < p.n) {
      const uint16_t* wr = (const uint16_t*)p.w + (uint64_t)n * p.k;
      for (uint32_t k = lane; k < p.k; k += 32u) {
        const float wv = bf16_to_f32(__ldg(wr + k));
        for (uint32_t m = 0; m < M; m++) acc[m] += wv * bf16_to_f32(x[(uint64_t)m * p.k + k]);
      }
    }
    for (uint32_t m = 0; m < M; m++) {
      float v = acc[m];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
      if (lane == 0) red[m * 64u + nl] = v;
    }
  }
  __syncthreads();
  finish_block(p, red, M, row0, blockIdx.x * 64u, tid, 256u);
}

/* ---- prefill: M > 8, the blocked GEMM ------------------------------------------------------------- */

constexpr uint32_t kGemmNB = 12;                       /* batches of 8 activation rows per block */
constexpr uint32_t kGemmW = 24;                        /* warps, and tiles, per block; a multiple of 4 */
constexpr uint32_t kGemmKW = 256;                      /* activation window, columns; a multiple of 64 */
constexpr uint32_t kGemmRows = kGemmNB * 8u;           /* activation rows per block */
constexpr uint32_t kGemmCols = kGemmW * 16u;           /* output rows per block: whole 64-column lines of Y */
constexpr uint32_t kGemmSteps = kGemmKW / 16u;         /* k-steps per window */
constexpr uint32_t kGemmLut = 4096;                    /* words of operand tables */
constexpr uint32_t kGemmScr = 64;                      /* words of scale / zero-point scratch per warp */
constexpr uint32_t kGemmStage = kGemmRows * kGemmKW * 2u;                       /* bytes of staged activations */
constexpr uint32_t kGemmRedRows = kGemmStage / (kGemmCols * 4u) / 8u * 8u;      /* activation rows per epilogue round */
constexpr uint32_t kGemmSlabBytes = 12u << 20;         /* activations a slab of the grid reads: half of L2 */

/* D(16×8, f32) = A(16×16, bf16) · B(16×8, bf16) [+ D]; the fragment maps of `mma_m16n8k16`. */
__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  const float zero = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(zero));
}
__device__ __forceinline__ void mma_bf16_acc(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/* The GEMM's operand tables, BF16. INT4: [zero point][byte] → both codes of the byte less the zero
 * point, small integers and so exact. MXFP8: [0, 256) one E4M3 code in the low half, [256, 512) the
 * same in the high half. */
template <int FMT>
__device__ __forceinline__ void gemm_lut(uint32_t* lut, uint32_t tid, uint32_t nthreads) {
  if (FMT == W_INT4) {
    for (uint32_t i = tid; i < 4096u; i += nthreads) {
      const int z = (int)(i >> 8), lo = (int)(i & 15u) - z, hi = (int)((i >> 4) & 15u) - z;
      lut[i] = (__float_as_uint((float)lo) >> 16) | (__float_as_uint((float)hi) & 0xFFFF0000u);
    }
  } else if (FMT == W_MXFP8) {
    for (uint32_t i = tid; i < 256u; i += nthreads) {
      const uint32_t b = f32_to_bf16(e4m3_value(i));
      lut[i] = b;
      lut[256u + i] = b << 16;
    }
  }
}

/* A warp's walk along its tile: the lines of the next 32-column group are requested while the
 * current group runs. `group` hands out the two A fragments of group g and the scales of the lane's
 * two rows; scales and zero points reach their lanes through the warp's scratch, one whole line at
 * a time (lines that end past their array are read lane by lane). */
template <int FMT>
struct GemmTile;

template <>
struct GemmTile<W_INT4> {
  const uint32_t* tw;
  uint32_t n0, n1, nsc, nzp;
  __device__ __forceinline__ void open(const LinP& p, uint32_t tile, uint32_t lane, uint32_t G) {
    tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;
    n0 = __ldg(tw);
    n1 = __ldg(tw + 32);
    nsc = lane < G * 8u ? __ldg(tw + G * 64u) : 0u;
    nzp = lane < G * 2u ? __ldg(tw + G * 72u) : 0u;
  }
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, const uint32_t* lut, uint32_t* scr, uint32_t a0[4], uint32_t a1[4], float& sl, float& sh) {
    const uint32_t r_lo = lane >> 2;
    if ((g & 3u) == 0u) {
      scr[lane] = nsc;
      const uint32_t nl = (g >> 2) + 1u;
      if (nl * 32u + lane < G * 8u) nsc = __ldg(tw + G * 64u + nl * 32u);
    }
    if ((g & 15u) == 0u) {
      scr[32u + lane] = nzp;
      const uint32_t nl = (g >> 4) + 1u;
      if (nl * 32u + lane < G * 2u) nzp = __ldg(tw + G * 72u + nl * 32u);
    }
    const uint32_t w0 = n0, w1 = n1;
    if (g + 1u < G) {
      n0 = __ldg(tw + (2u * g + 2u) * 32u);
      n1 = __ldg(tw + (2u * g + 3u) * 32u);
    }
    const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
    const uint32_t* ll = lut + ((zw[0] >> (4u * r_lo)) & 15u) * 256u;
    const uint32_t* lh = lut + ((zw[1] >> (4u * r_lo)) & 15u) * 256u;
    const uint16_t* sc = (const uint16_t*)scr + (g & 3u) * 16u + r_lo;
    sl = bf16_to_f32(sc[0]);
    sh = bf16_to_f32(sc[8]);
    a0[0] = ll[w0 & 255u];
    a0[1] = lh[(w0 >> 8) & 255u];
    a0[2] = ll[(w0 >> 16) & 255u];
    a0[3] = lh[w0 >> 24];
    a1[0] = ll[w1 & 255u];
    a1[1] = lh[(w1 >> 8) & 255u];
    a1[2] = ll[(w1 >> 16) & 255u];
    a1[3] = lh[w1 >> 24];
  }
};

template <>
struct GemmTile<W_MXFP8> {
  const unsigned long long* tw;
  const uint32_t* ts;
  unsigned long long q0, q1;
  uint32_t nsc;
  __device__ __forceinline__ void open(const LinP& p, uint32_t tile, uint32_t lane, uint32_t G) {
    const uint8_t* t = p.w + (uint64_t)tile * p.stride;
    tw = (const unsigned long long*)t + lane;
    ts = (const uint32_t*)(t + (uint64_t)G * 512u) + lane;
    q0 = __ldg(tw);
    q1 = __ldg(tw + 32);
    nsc = lane < G * 4u ? __ldg(ts) : 0u;
  }
  __device__ __forceinline__ void frag(uint32_t a[4], unsigned long long q, const uint32_t* lut) {
    const uint32_t lo = (uint32_t)q, hi = (uint32_t)(q >> 32);
    a[0] = lut[lo & 255u] | lut[256u + ((lo >> 8) & 255u)];
    a[1] = lut[(lo >> 16) & 255u] | lut[256u + (lo >> 24)];
    a[2] = lut[hi & 255u] | lut[256u + ((hi >> 8) & 255u)];
    a[3] = lut[(hi >> 16) & 255u] | lut[256u + (hi >> 24)];
  }
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, const uint32_t* lut, uint32_t* scr, uint32_t a0[4], uint32_t a1[4], float& sl, float& sh) {
    if ((g & 7u) == 0u) {
      scr[lane] = nsc;
      const uint32_t nl = (g >> 3) + 1u;
      if (nl * 32u + lane < G * 4u) nsc = __ldg(ts + nl * 32u);
    }
    const unsigned long long w0 = q0, w1 = q1;
    if (g + 1u < G) {
      q0 = __ldg(tw + (2u * g + 2u) * 32u);
      q1 = __ldg(tw + (2u * g + 3u) * 32u);
    }
    const uint8_t* sc = (const uint8_t*)scr + (g & 7u) * 16u + (lane >> 2);
    const uint32_t e_lo = sc[0], e_hi = sc[8];
    /* numerics::e8m0_to_f32: 2^(e−127); e = 0 is the subnormal 2^-127, e = 255 NaN. */
    sl = e_lo == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e_lo ? e_lo << 23 : 0x00400000u);
    sh = e_hi == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e_hi ? e_hi << 23 : 0x00400000u);
    frag(a0, w0, lut);
    frag(a1, w1, lut);
  }
};

/* Row-major BF16, 16 rows as a tile: the lane's words of rows lane/4 and lane/4 + 8 are its A
 * registers as stored. No scales: the group sums accumulate in place. */
template <>
struct GemmTile<W_BF16> {
  const uint32_t *lo, *hi;
  uint32_t n[8];
  __device__ __forceinline__ void fetch(uint32_t g) {
    const uint32_t* l = lo + g * 16u;
    const uint32_t* h = hi + g * 16u;
    n[0] = __ldg(l);
    n[1] = __ldg(h);
    n[2] = __ldg(l + 4);
    n[3] = __ldg(h + 4);
    n[4] = __ldg(l + 8);
    n[5] = __ldg(h + 8);
    n[6] = __ldg(l + 12);
    n[7] = __ldg(h + 12);
  }
  __device__ __forceinline__ void open(const LinP& p, uint32_t tile, uint32_t lane, uint32_t) {
    const uint16_t* t = (const uint16_t*)(p.w + (uint64_t)tile * p.stride);
    lo = (const uint32_t*)(t + (uint64_t)(lane >> 2) * p.k) + (lane & 3u);
    hi = (const uint32_t*)(t + (uint64_t)((lane >> 2) + 8u) * p.k) + (lane & 3u);
    fetch(0);
  }
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t, const uint32_t*, uint32_t*, uint32_t a0[4], uint32_t a1[4], float& sl, float& sh) {
    for (int i = 0; i < 4; i++) {
      a0[i] = n[i];
      a1[i] = n[4 + i];
    }
    if (g + 1u < G) fetch(g + 1u);
    sl = sh = 1.0f;
  }
};

/* 64 outputs of one activation row, two per lane, from the block's reduced values through the
 * epilogue into a whole line of Y. WHT64_HALF is the rotation `H(sign ⊙ v) / 8` of
 * numerics::wht64_rotate as six butterfly stages across the warp. */
__device__ __forceinline__ void gemm_store(const LinP& p, const float* v, uint32_t row, uint32_t n, uint32_t lane) {
  float v0 = v[2u * lane], v1 = v[2u * lane + 1u];
  const bool live = row < p.m && n < p.n;
  const uint64_t at = (uint64_t)row * p.n + n;
  if (p.epilogue == SPK_EPI_WHT64_HALF) {
    if ((p.wht_mask >> (2u * lane)) & 1ull) v0 = -v0;
    if ((p.wht_mask >> (2u * lane + 1u)) & 1ull) v1 = -v1;
    float a = v0 + v1, b = v0 - v1;
    for (uint32_t s = 0; s < 5u; s++) {
      const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 1 << s), pb = __shfl_xor_sync(0xFFFFFFFFu, b, 1 << s);
      const bool upper = (lane >> s) & 1u;
      a = upper ? pa - a : a + pa;
      b = upper ? pb - b : b + pb;
    }
    if (live) *(uint32_t*)((uint16_t*)p.y + at) = (uint32_t)f32_to_f16(a * 0.125f) | ((uint32_t)f32_to_f16(b * 0.125f) << 16);
    return;
  }
  if (!live) return;
  switch (p.epilogue) {
    case SPK_EPI_NONE:
      *(uint32_t*)((uint16_t*)p.y + at) = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
      break;
    case SPK_EPI_CLAMPED_RELU2_BF16:
      *(uint32_t*)((uint16_t*)p.y + at) =
          (uint32_t)f32_to_bf16(clamped_relu2_bf16(round_bf16(v0), p.clamp)) | ((uint32_t)f32_to_bf16(clamped_relu2_bf16(round_bf16(v1), p.clamp)) << 16);
      break;
    case SPK_EPI_ADD_BF16: {
      const uint32_t ad = *(const uint32_t*)(p.add + at);
      *(uint32_t*)((uint16_t*)p.y + at) =
          (uint32_t)f32_to_bf16(__fadd_rn(v0, bf16_to_f32((uint16_t)ad))) | ((uint32_t)f32_to_bf16(__fadd_rn(v1, bf16_to_f32((uint16_t)(ad >> 16)))) << 16);
      break;
    }
    case SPK_EPI_HALF:
      *(uint32_t*)((uint16_t*)p.y + at) = (uint32_t)f32_to_f16(v0) | ((uint32_t)f32_to_f16(v1) << 16);
      break;
    default: /* SPK_EPI_F32 */
      *(unsigned long long*)((float*)p.y + at) = (unsigned long long)__float_as_uint(v0) | ((unsigned long long)__float_as_uint(v1) << 32);
      break;
  }
}

/* Y[m, n] = Σ_g scale[n, g] · Σ_c (code[n, c] − zp[n, g]) · x[m, c] for M rows.
 *
 * Grid (x, y, z) = (row block within a slab, tile group, slab): blocks that share a tile group are
 * neighbours, and a slab's activations (≤ kGemmSlabBytes) stay in L2 while every tile group passes
 * over them, so the weights come from DRAM once per slab and everything else from L2.
 *
 * Per window of kGemmKW columns the block stages its 96 rows: a warp reads a row's 64 columns as
 * one line and stores each lane's BF16 pair where the B fragment of (batch, k-step) wants it —
 * lane (row, t) of a k-step holds columns 2t, 2t+1 and 8+2t, 9+2t as one 64-bit word. Then every
 * warp walks its tile across the window: per 32-column group two A fragments, and per batch two
 * MMAs chained through one temporary whose FP32 sums — exact integers times BF16, or E4M3 times
 * BF16 — are scaled into the batch's accumulators, as K03 does.
 *
 * The epilogue reuses the staging area as red[activation row][output row], kGemmRedRows rows a
 * round, and writes whole 64-output lines.
 *
 * Shared memory, in 4-byte words: lut[kGemmLut] | scr[W·kGemmScr] | xs (BF16 fragments, then red). */
template <int FMT>
__global__ void __launch_bounds__(kGemmW * 32, 1) k_linear_gemm(LinP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  const uint32_t G = p.k / 32u;
  uint32_t* lut = smem;
  uint32_t* scr = lut + kGemmLut + warp * kGemmScr;
  uint32_t* xs = lut + kGemmLut + kGemmW * kGemmScr;
  float* red = (float*)xs;
  const unsigned long long* xs64 = (const unsigned long long*)xs;
  const uint32_t m0 = (blockIdx.z * p.slab + blockIdx.x) * kGemmRows;
  if (m0 >= p.m) return;
  const uint32_t nb_live = (min(kGemmRows, p.m - m0) + 7u) / 8u;
  const uint32_t tile = blockIdx.y * kGemmW + warp;
  const bool live = tile < p.n / 16u;

  GemmTile<FMT> wt;
  if (live) wt.open(p, tile, lane, G);
  gemm_lut<FMT>(lut, tid, kGemmW * 32u);
  float tot[kGemmNB][4];
#pragma unroll
  for (int b = 0; b < (int)kGemmNB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

  for (uint32_t k0 = 0; k0 < p.k; k0 += kGemmKW) {
    const uint32_t kw = min(kGemmKW, p.k - k0);
    /* Rows r ≡ warp (mod W); the lines of a row are in flight together. */
    for (uint32_t r = warp; r < kGemmRows; r += kGemmW) {
      const bool in = m0 + r < p.m;
      const uint32_t* xr = (const uint32_t*)(p.x + (uint64_t)(m0 + (in ? r : 0u)) * p.k + k0) + lane;
      uint32_t* dst = xs + ((r >> 3) * kGemmSteps * 32u + (lane >> 3) * 32u + (r & 7u) * 4u + (lane & 3u)) * 2u + ((lane >> 2) & 1u);
      uint32_t v[kGemmKW / 64u];
#pragma unroll
      for (int c = 0; c < (int)(kGemmKW / 64u); c++) v[c] = (in && c * 64u + 2u * lane < kw) ? __ldg(xr + c * 32) : 0u;
#pragma unroll
      for (int c = 0; c < (int)(kGemmKW / 64u); c++) dst[c * 256] = v[c];
    }
    __syncthreads();
    if (live) {
      for (uint32_t gl = 0; gl < kw / 32u; gl++) {
        uint32_t a0[4], a1[4];
        float sl, sh;
        wt.group(k0 / 32u + gl, G, lane, lut, scr, a0, a1, sl, sh);
        const unsigned long long* xb = xs64 + (2u * gl) * 32u + lane;
#pragma unroll
        for (int b = 0; b < (int)kGemmNB; b++) {
          if ((uint32_t)b >= nb_live) break;
          unsigned long long q = xb[b * (int)(kGemmSteps * 32u)];
          if (FMT == W_BF16) {
            mma_bf16_acc(tot[b], a0, (uint32_t)q, (uint32_t)(q >> 32));
            q = xb[b * (int)(kGemmSteps * 32u) + 32];
            mma_bf16_acc(tot[b], a1, (uint32_t)q, (uint32_t)(q >> 32));
          } else {
            float c[4];
            mma_bf16(c, a0, (uint32_t)q, (uint32_t)(q >> 32));
            q = xb[b * (int)(kGemmSteps * 32u) + 32];
            mma_bf16_acc(c, a1, (uint32_t)q, (uint32_t)(q >> 32));
            tot[b][0] = fmaf(sl, c[0], tot[b][0]);
            tot[b][1] = fmaf(sl, c[1], tot[b][1]);
            tot[b][2] = fmaf(sh, c[2], tot[b][2]);
            tot[b][3] = fmaf(sh, c[3], tot[b][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  /* The lane holds tile rows r_lo, r_lo + 8 and, per batch, activation rows 2tq, 2tq + 1. Warp w
   * then writes column chunk w % (W/4) of rows w / (W/4) + 4i. */
  for (uint32_t rd = 0; rd * kGemmRedRows < nb_live * 8u; rd++) {
#pragma unroll
    for (int b = 0; b < (int)kGemmNB; b++) {
      if ((uint32_t)b * 8u >= rd * kGemmRedRows && (uint32_t)b * 8u < (rd + 1u) * kGemmRedRows) {
        float* dst = red + ((uint32_t)b * 8u - rd * kGemmRedRows + 2u * tq) * kGemmCols + warp * 16u + r_lo;
        dst[0] = tot[b][0];
        dst[kGemmCols] = tot[b][1];
        dst[8] = tot[b][2];
        dst[kGemmCols + 8u] = tot[b][3];
      }
    }
    __syncthreads();
    const uint32_t ch = warp % (kGemmW / 4u);
    for (uint32_t rr = warp / (kGemmW / 4u); rr < kGemmRedRows; rr += 4u)
      gemm_store(p, red + rr * kGemmCols + ch * 64u, m0 + rd * kGemmRedRows + rr, blockIdx.y * kGemmCols + ch * 64u + 2u * lane, lane);
    __syncthreads();
  }
}

/* ---- launch plans -------------------------------------------------------------------------------- */

uint32_t decode_smem(int fmt, uint32_t ks, uint32_t m, uint32_t k) {
  return 4u * (256u + 4u * ks * 128u + 512u + (fmt == W_INT4 ? (k / 32u) * 8u : 0u)) + (uint32_t)spk_up((uint64_t)m * k * 2u, 4);
}

constexpr uint32_t kGemmSmem = 4u * (kGemmLut + kGemmW * kGemmScr) + kGemmStage;

/* Column ranges per tile: enough warps to keep every SM streaming when a matrix has few rows. */
uint32_t plan_ksplit(uint32_t hint, uint32_t tiles, uint32_t groups) {
  uint32_t ks = (hint == 2 || hint == 4 || hint == 8) ? hint : tiles >= 768 ? 1 : tiles >= 384 ? 2 : tiles >= 192 ? 4 : 8;
  while (ks > 1 && ks > groups) ks /= 2;
  return ks;
}

template <int FMT>
SpkStatus allow_smem(SpkRt* rt) {
  static bool done = false;
  if (done) return SPK_OK;
  SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_decode<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
  SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_gemm<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
  done = true;
  return SPK_OK;
}

uint32_t u4_smem(uint32_t groups) { return 4u * (groups * 70u + kU4Warps * 80u); }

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

SpkStatus launch_u4(SpkRt* rt, LinP p) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_u4, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const uint32_t tiles = p.n / 16u, groups = p.k / 32u;
  const uint32_t ks = u4_ksplit(tiles, groups);
  const uint32_t tpr = kU4Warps / ks;
  const uint32_t blocks = min(kU4Blocks, (tiles + tpr - 1u) / tpr);
  p.m = 1;
  p.ksplit = ks;
  p.rounds = (tiles + blocks * tpr - 1u) / (blocks * tpr);
  spk_launch(rt, k_linear_u4, blocks, kU4Warps * 32u, u4_smem(groups), p);
  return spk_launched(rt, "K03 linear_decode_u4");
}

uint32_t u4_rows_smem(uint32_t groups, uint32_t rows, uint32_t warps) { return 4u * (((rows + 1u) / 2u) * groups * 64u + rows * groups * 6u + warps * (64u + 16u * rows)); }

template <int R>
SpkStatus launch_u4_rows(SpkRt* rt, LinP p) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_u4_rows<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const uint32_t tiles = p.n / 16u, groups = p.k / 32u;
  const uint32_t ks = u4_ksplit(tiles, groups);
  /* As few rounds as the device holds the matrix in, then every round as full as the others: a
   * last round of a few tiles streams from a few SMs only. The tiles of a round are spread over
   * all SMs with fewer warps each rather than over fewer SMs. Which block takes which tiles does
   * not change what a tile computes. */
  const uint32_t most = max(kU4RowsWarps / ks, 1u), cap = kU4RowsBlocks;
  p.rounds = (tiles + cap * most - 1u) / (cap * most);
  const uint32_t tpr = (tiles + cap * p.rounds - 1u) / (cap * p.rounds);
  const uint32_t blocks = (tiles + p.rounds * tpr - 1u) / (p.rounds * tpr), warps = tpr * ks;
  p.m = R;
  p.ksplit = ks;
  spk_launch(rt, k_linear_u4_rows<R>, blocks, warps * 32u, u4_rows_smem(groups, R, warps), p);
  return spk_launched(rt, "K03 linear_decode_u4 rows");
}

/* A decode window over a matrix whose single row takes the 4-bit path: the same arithmetic for
 * every row, as many rows per launch as the staging holds (all of them at the model's shapes). */
SpkStatus launch_u4_window(SpkRt* rt, const LinP& p) {
  const uint32_t groups = p.k / 32u, rows = p.m;
  const uint64_t ybytes = p.epilogue == SPK_EPI_F32 ? 4 : 2;
  uint32_t per = min(rows, kU4MaxRows);
  while (per > 1u && u4_rows_smem(groups, per, kU4RowsWarps) > kSmemLimit) per--;
  for (uint32_t r = 0; r < rows; r += per) {
    LinP q = p;
    const uint32_t m = rows - r < per ? rows - r : per;
    q.x = p.x + (uint64_t)r * p.k;
    q.y = (uint8_t*)p.y + (uint64_t)r * p.n * ybytes;
    q.add = p.add ? p.add + (uint64_t)r * p.n : nullptr;
    switch (m) {
      case 1: SPK_TRY(launch_u4(rt, q)); break;
      case 2: SPK_TRY(launch_u4_rows<2>(rt, q)); break;
      case 3: SPK_TRY(launch_u4_rows<3>(rt, q)); break;
      default: SPK_TRY(launch_u4_rows<4>(rt, q)); break;
    }
  }
  return SPK_OK;
}

/* `steps`: the rows of a step program (K03). Every row then has the bits it has alone, whatever the
 * number of rows; prefill (K04) takes the GEMM over 8 rows. */
template <int FMT>
SpkStatus launch_tiles(SpkRt* rt, LinP p, uint32_t ksplit_hint, bool commit, bool steps) {
  SPK_TRY(allow_smem<FMT>(rt));
  const uint32_t tiles = p.n / 16u, groups = p.k / 32u;
  const uint32_t rows = p.m;
  if (FMT == W_INT4 && u4_applies(p, rows, commit)) return launch_u4(rt, p);
  if (FMT == W_INT4 && !commit && (steps || rows <= kU4MaxRows) && u4_applies(p, 1u, false)) return launch_u4_window(rt, p);
  if (commit || steps || rows <= 8u) {
    /* Weight-stationary: as many rows per pass as the activations fit beside the tables. */
    uint32_t ks = plan_ksplit(ksplit_hint, tiles, groups);
    uint32_t per = commit ? 1u : min(rows, 8u);
    while (per > 1u && decode_smem(FMT, ks, per, p.k) > kSmemLimit) per--;
    while (ks > 1u && decode_smem(FMT, ks, per, p.k) > kSmemLimit) ks /= 2;
    SPK_REQUIRE(rt, decode_smem(FMT, ks, per, p.k) <= kSmemLimit, "K03: K = %u does not fit the activation staging", p.k);
    p.ksplit = ks;
    const uint64_t ybytes = p.epilogue == SPK_EPI_F32 ? 4 : 2;
    for (uint32_t r = 0; r < (commit ? 1u : rows); r += per) {
      LinP q = p;
      q.m = commit ? 1u : (rows - r < per ? rows - r : per);
      q.x = p.x + (uint64_t)r * p.k;
      q.y = (uint8_t*)p.y + (uint64_t)r * p.n * ybytes;
      q.add = p.add ? p.add + (uint64_t)r * p.n : nullptr;
      spk_launch(rt, k_linear_decode<FMT>, (tiles + 3u) / 4u, 128u * ks, decode_smem(FMT, ks, q.m, p.k), q);
      SPK_TRY(spk_launched(rt, "K03 linear_decode"));
    }
    return SPK_OK;
  }
  /* One launch: slabs of row blocks whose activations fit kGemmSlabBytes, every tile group over
   * each slab in turn. */
  const uint32_t blocks = (rows + kGemmRows - 1u) / kGemmRows;
  const uint32_t fit = kGemmSlabBytes / (2u * p.k) / kGemmRows;
  p.slab = min(blocks, max(fit, 1u));
  const dim3 grid(p.slab, (tiles + kGemmW - 1u) / kGemmW, (blocks + p.slab - 1u) / p.slab);
  spk_launch(rt, k_linear_gemm<FMT>, grid, kGemmW * 32u, kGemmSmem, p);
  return spk_launched(rt, "K04 linear_prefill");
}

SpkStatus launch_bf16(SpkRt* rt, LinP p, bool commit) {
  const uint64_t ybytes = p.epilogue == SPK_EPI_F32 ? 4 : 2;
  const uint32_t rows = commit ? 1u : p.m;
  for (uint32_t r = 0; r < rows; r += 8u) {
    LinP q = p;
    q.m = commit ? 1u : (rows - r < 8u ? rows - r : 8u);
    q.x = p.x + (uint64_t)r * p.k;
    q.y = (uint8_t*)p.y + (uint64_t)r * p.n * ybytes;
    q.add = p.add ? p.add + (uint64_t)r * p.n : nullptr;
    spk_launch(rt, k_linear_decode_bf16, (p.n + 63u) / 64u, 256, 0, q);
    SPK_TRY(spk_launched(rt, "K03 linear_decode_bf16"));
  }
  return SPK_OK;
}

}  // namespace

static SpkStatus linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what, bool steps) {
  const SpkWeight& w = a->w;
  SPK_REQUIRE(rt, w.dev && a->x && a->y, "%s: null weight, input or output", what);
  SPK_REQUIRE(rt, w.n > 0 && w.k > 0 && a->rows > 0, "%s: empty shape", what);
  SPK_REQUIRE(rt, a->epilogue <= SPK_EPI_HALF, "%s: unknown epilogue %u", what, a->epilogue);
  SPK_REQUIRE(rt, a->epilogue != SPK_EPI_ADD_BF16 || a->add, "%s: ADD_BF16 without an addend", what);
  SPK_REQUIRE(rt, a->epilogue != SPK_EPI_WHT64_HALF || w.n % 64u == 0, "%s: the WHT64 epilogue needs N multiple of 64", what);
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, !commit || a->ctl, "%s: ROWS_COMMIT needs the step control block", what);
  LinP p;
  p.w = (const uint8_t*)w.dev;
  p.stride = w.stride_bytes;
  p.x = (const uint16_t*)a->x;
  p.y = a->y;
  p.add = (const uint16_t*)a->add;
  p.ctl = a->ctl;
  p.wht_mask = a->wht_sign_mask;
  p.clamp = a->clamp == 0.0f ? 16.0f : a->clamp;
  p.n = w.n;
  p.k = w.k;
  p.m = a->rows;
  p.epilogue = a->epilogue;
  p.row_sel = a->row_sel;
  p.ksplit = 1;
  p.rounds = 1;
  p.slab = 1;
  switch (w.format) {
    case SPK_FMT_INT4G32_T16:
      SPK_REQUIRE(rt, w.n % 16u == 0 && w.k % 32u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 296u, "%s: malformed INT4G32_T16 [%u, %u]", what, w.n, w.k);
      return launch_tiles<W_INT4>(rt, p, a->ksplit, commit, steps);
    case SPK_FMT_MXFP8_T16:
      SPK_REQUIRE(rt, w.n % 16u == 0 && w.k % 32u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 528u, "%s: malformed MXFP8_T16 [%u, %u]", what, w.n, w.k);
      return launch_tiles<W_MXFP8>(rt, p, a->ksplit, commit, steps);
    case SPK_FMT_RAW_BF16:
      /* More than 8 rows: the tensor-core GEMM over 16-row "tiles" (the router gate in prefill). */
      if (!commit && !steps && a->rows > 8u && w.n % 16u == 0 && w.k % 32u == 0) {
        p.stride = 32ull * w.k;
        return launch_tiles<W_BF16>(rt, p, a->ksplit, commit, steps);
      }
      return launch_bf16(rt, p, commit);
    default:
      return spk_fail(rt, SPK_E_INVALID, "%s: format %u is not a dense linear format", what, w.format);
  }
}

/* Shared by K04, the router gate of prefill and the full head of K13. */
SpkStatus spk_linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what) { return linear_launch(rt, a, what, false); }

extern "C" SpkStatus spk_k_linear_decode(SpkRt* rt, const SpkLinearArgs* a) {
  SPK_ARGS(rt, a, "K03");
  return linear_launch(rt, a, "K03", true);
}

extern "C" SpkStatus spk_k_linear_prefill(SpkRt* rt, const SpkLinearArgs* a) {
  SPK_ARGS(rt, a, "K04");
  return spk_linear_launch(rt, a, "K04");
}

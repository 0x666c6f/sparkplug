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
 * take to arrive.
 *
 * Prefill (M > 8): a block owns 4 tiles × 64 activation rows; each warp keeps 4 × (16 × 8)
 * accumulators (32 activation rows) and re-uses one dequantised A fragment for four MMAs. The
 * activations are staged per window of 192 columns. Blocks that share tiles are adjacent in the
 * grid so that their weight reads after the first come from L2.
 */
#include "common.cuh"

namespace {

enum { W_INT4 = 0, W_MXFP8 = 1, W_BF16 = 2 };   /* W_BF16: row-major BF16, 16 rows as one "tile" */

constexpr uint32_t kSmemLimit = 98304;     /* per block; the device allows 101,376 (opt-in) */
constexpr uint32_t kWin = 192;             /* prefill activation window, columns */
constexpr uint32_t kRowsPerBlock = 64;     /* prefill activation rows per block */
constexpr uint32_t kSlabRows = 2048;       /* prefill rows per launch: the slab stays in L2 */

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

/* The A fragment of lane `lane` for sub-tile `sub` (= 2g + s) of a tile; `k` is the row length
 * of a row-major BF16 matrix. */
template <int FMT>
__device__ __forceinline__ void load_a(uint32_t a[4], const uint8_t* tile, uint32_t sub, uint32_t lane, const uint32_t* lut, uint32_t k) {
  if (FMT == W_INT4) {
    const uint32_t w = __ldg((const uint32_t*)tile + sub * 32u + lane);
    a[0] = lut[w & 255u];
    a[1] = lut[(w >> 8) & 255u];
    a[2] = lut[(w >> 16) & 255u];
    a[3] = lut[w >> 24];
  } else if (FMT == W_MXFP8) {
    const unsigned long long q = __ldg((const unsigned long long*)tile + sub * 32u + lane);
    const uint32_t lo = (uint32_t)q, hi = (uint32_t)(q >> 32);
    a[0] = lut[lo & 255u] | (lut[(lo >> 8) & 255u] << 16);
    a[1] = lut[(lo >> 16) & 255u] | (lut[lo >> 24] << 16);
    a[2] = lut[hi & 255u] | (lut[(hi >> 8) & 255u] << 16);
    a[3] = lut[(hi >> 16) & 255u] | (lut[hi >> 24] << 16);
  } else {
    /* Rows lane/4 and lane/4 + 8, column pairs 2(lane%4) and 8 + 2(lane%4) of the sub-tile. */
    const uint32_t* lo = (const uint32_t*)((const uint16_t*)tile + (uint64_t)(lane >> 2) * k + sub * 16u) + (lane & 3u);
    const uint32_t* hi = (const uint32_t*)((const uint16_t*)tile + (uint64_t)((lane >> 2) + 8u) * k + sub * 16u) + (lane & 3u);
    a[0] = bf16x2_to_f16x2(__ldg(lo));
    a[1] = bf16x2_to_f16x2(__ldg(hi));
    a[2] = bf16x2_to_f16x2(__ldg(lo + 4));
    a[3] = bf16x2_to_f16x2(__ldg(hi + 4));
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
__global__ void k_linear_decode(LinP p) {
  extern __shared__ uint32_t smem[];
  const uint32_t KS = p.ksplit, nthreads = blockDim.x, tid = threadIdx.x;
  const uint32_t G = p.k / 32u, M = p.m;
  uint32_t* lut = smem;
  float* part = (float*)(lut + 256);
  float* red = part + 4u * KS * 128u;
  float* sx = red + 512;
  uint16_t* xs = (uint16_t*)(sx + (FMT == W_INT4 ? G * 8u : 0u));
  const uint32_t row0 = first_row(p);

  build_lut<FMT>(lut, tid, nthreads);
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
    for (uint32_t g = g0; g < g1; g++) {
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      uint32_t a[4], b[2];
      load_a<FMT>(a, tile, 2u * g, lane, lut, p.k);
      b[0] = xb[g * 16u] & bmask;
      b[1] = xb[g * 16u + 4u] & bmask;
      mma_m16n8k16(c, a, b);
      load_a<FMT>(a, tile, 2u * g + 1u, lane, lut, p.k);
      b[0] = xb[g * 16u + 8u] & bmask;
      b[1] = xb[g * 16u + 12u] & bmask;
      mma_m16n8k16(c, a, b);
      GroupScale<FMT> gs;
      gs.load(tile, G, g, r_lo);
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
  const uint32_t row0 = first_row(p);
  const uint16_t* x = p.x + (uint64_t)row0 * p.k;
  const uint32_t tiles = p.n / 16u, TPR = W / KS, tloc = warp / KS;
  const uint32_t g0 = ((warp % KS) * G) / KS, g1 = ((warp % KS + 1u) * G) / KS;
  const uint32_t per_round = gridDim.x * TPR;

  /* The warp's first lines are on their way while the block stages the activations. */
  uint32_t n0 = 0, n1 = 0, nsc = 0, nzp = 0;
  uint32_t tile = blockIdx.x * TPR + tloc;
#define U4_PRELOAD()                                                                    \
  if (tile < tiles) {                                                                   \
    const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)tile * p.stride) + lane;     \
    n0 = __ldg(tw + (2u * g0) * 32u);                                                   \
    n1 = __ldg(tw + (2u * g0 + 1u) * 32u);                                              \
    nsc = __ldg(tw + G * 64u + (g0 >> 2) * 32u);                                        \
    nzp = __ldg(tw + G * 72u + (g0 >> 4) * 32u);                                        \
  }
  U4_PRELOAD();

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
          if (nl * 4u < g1) nsc = __ldg(tw + G * 64u + nl * 32u);
        }
        if (g == g0 || (g & 15u) == 0u) {
          scr[32u + lane] = nzp;
          const uint32_t nl = (g >> 4) + 1u;
          if (nl * 16u < g1) nzp = __ldg(tw + G * 72u + nl * 32u);
        }
        const uint32_t w0 = n0, w1 = n1;
        if (g + 1u < g1) {
          n0 = __ldg(tw + (2u * g + 2u) * 32u);
          n1 = __ldg(tw + (2u * g + 3u) * 32u);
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

/* RAW_BF16 weights, M ≤ 8: a block owns 64 output rows, a warp 8 of them in turn; FP32 throughout. */
__global__ void __launch_bounds__(256) k_linear_decode_bf16(LinP p) {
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

/* ---- prefill: M > 8, tensor-core GEMM ------------------------------------------------------------ */

/* Shared memory, in 4-byte words: lut[256] | red[64·64] | sx[(kWin/32)·64] | xs (FP16 [64][kWin]).
 * Grid: x = activation-row block (64 rows), y = tile quad — blocks sharing tiles are adjacent. */
template <int FMT>
__global__ void __launch_bounds__(256) k_linear_prefill(LinP p) {
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / 32u;
  uint32_t* lut = smem;
  float* red = (float*)(lut + 256);
  float* sx = red + 4096;
  uint16_t* xs = (uint16_t*)(sx + (kWin / 32u) * 64u);
  const uint32_t m0 = blockIdx.x * kRowsPerBlock;          /* first activation row of the block */
  const uint32_t rows_here = min(kRowsPerBlock, p.m - m0);
  const uint32_t tl = warp & 3u, half = warp >> 2;
  const uint32_t t = blockIdx.y * 4u + tl;
  const uint32_t tq = lane & 3u, r_lo = lane >> 2;
  const bool live = t < p.n / 16u && half * 32u < rows_here;
  const uint8_t* tile = p.w + (uint64_t)t * p.stride;

  build_lut<FMT>(lut, tid, 256u);
  float tot[4][4];
  for (int bt = 0; bt < 4; bt++)
    for (int j = 0; j < 4; j++) tot[bt][j] = 0.0f;

  for (uint32_t k0 = 0; k0 < p.k; k0 += kWin) {
    const uint32_t kw = min(kWin, p.k - k0);
    /* Stage the window: 64 rows × kw columns as FP16 (rows past the end are zero). */
    for (uint32_t i = tid; i < kRowsPerBlock * kw; i += 256u) {
      const uint32_t ml = i / kw, kk = i % kw;
      xs[ml * kWin + kk] = ml < rows_here ? f32_to_f16(bf16_to_f32(p.x[(uint64_t)(m0 + ml) * p.k + k0 + kk])) : (uint16_t)0;
    }
    __syncthreads();
    if (FMT == W_INT4) {
      for (uint32_t i = tid; i < (kw / 32u) * 64u; i += 256u) {
        const uint32_t gl = i >> 6, ml = i & 63u;
        const uint16_t* xr = xs + ml * kWin + gl * 32u;
        float s = 0.0f;
        for (uint32_t c = 0; c < 32u; c++) s += f16_to_f32(xr[c]);
        sx[i] = s;
      }
      __syncthreads();
    }
    if (live) {
      /* The lane's B fragments: activation rows half·32 + bt·8 + lane/4, bt = 0..3. */
      const uint32_t* xb = (const uint32_t*)(xs + (half * 32u + (lane >> 2)) * kWin) + tq;
      for (uint32_t gl = 0; gl < kw / 32u; gl++) {
        const uint32_t g = k0 / 32u + gl;
        float c[4][4];
        for (int bt = 0; bt < 4; bt++)
          for (int j = 0; j < 4; j++) c[bt][j] = 0.0f;
        for (uint32_t s = 0; s < 2u; s++) {
          uint32_t a[4], b[2];
          load_a<FMT>(a, tile, 2u * g + s, lane, lut, p.k);
          for (uint32_t bt = 0; bt < 4u; bt++) {
            const uint32_t* xw = xb + bt * 8u * (kWin / 2u) + gl * 16u + s * 8u;
            b[0] = xw[0];
            b[1] = xw[4];
            mma_m16n8k16(c[bt], a, b);
          }
        }
        GroupScale<FMT> gs;
        gs.load(tile, G, g, r_lo);
        for (uint32_t bt = 0; bt < 4u; bt++) {
          if (FMT == W_INT4) {
            const float* sg = sx + gl * 64u + half * 32u + bt * 8u + 2u * tq;
            tot[bt][0] += gs.s_lo * (c[bt][0] - gs.z_lo * sg[0]);
            tot[bt][1] += gs.s_lo * (c[bt][1] - gs.z_lo * sg[1]);
            tot[bt][2] += gs.s_hi * (c[bt][2] - gs.z_hi * sg[0]);
            tot[bt][3] += gs.s_hi * (c[bt][3] - gs.z_hi * sg[1]);
          } else {
            tot[bt][0] += gs.s_lo * c[bt][0];
            tot[bt][1] += gs.s_lo * c[bt][1];
            tot[bt][2] += gs.s_hi * c[bt][2];
            tot[bt][3] += gs.s_hi * c[bt][3];
          }
        }
      }
    }
    __syncthreads();
  }
  /* red[activation row][output row]: the lane holds tile rows r_lo, r_lo + 8 and, per batch,
   * activation rows 2tq, 2tq + 1. */
  for (uint32_t bt = 0; bt < 4u; bt++) {
    const uint32_t ml = half * 32u + bt * 8u + 2u * tq;
    const uint32_t nl = tl * 16u + r_lo;
    red[ml * 64u + nl] = tot[bt][0];
    red[(ml + 1u) * 64u + nl] = tot[bt][1];
    red[ml * 64u + nl + 8u] = tot[bt][2];
    red[(ml + 1u) * 64u + nl + 8u] = tot[bt][3];
  }
  __syncthreads();
  finish_block(p, red, rows_here, m0, blockIdx.y * 64u, tid, 256u);
}

/* ---- launch plans -------------------------------------------------------------------------------- */

uint32_t decode_smem(int fmt, uint32_t ks, uint32_t m, uint32_t k) {
  return 4u * (256u + 4u * ks * 128u + 512u + (fmt == W_INT4 ? (k / 32u) * 8u : 0u)) + (uint32_t)spk_up((uint64_t)m * k * 2u, 4);
}

uint32_t prefill_smem() { return 4u * (256u + 4096u + (kWin / 32u) * 64u) + kRowsPerBlock * kWin * 2u; }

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
  SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_prefill<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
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
 * that a matrix with few rows still has every warp streaming (M1_NOTES.md §5.2.3). */
SpkStatus launch_u4(SpkRt* rt, LinP p) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_u4, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const uint32_t tiles = p.n / 16u, groups = p.k / 32u;
  uint32_t ks = 1;
  for (uint32_t c : {12u, 8u, 6u, 4u, 3u, 2u}) {
    if (c * 4u <= groups && tiles * c <= kU4Blocks * kU4Warps) {
      ks = c;
      break;
    }
  }
  const uint32_t tpr = kU4Warps / ks;
  const uint32_t blocks = min(kU4Blocks, (tiles + tpr - 1u) / tpr);
  p.m = 1;
  p.ksplit = ks;
  p.rounds = (tiles + blocks * tpr - 1u) / (blocks * tpr);
  k_linear_u4<<<blocks, kU4Warps * 32u, u4_smem(groups), rt->stream>>>(p);
  return spk_launched(rt, "K03 linear_decode_u4");
}

template <int FMT>
SpkStatus launch_tiles(SpkRt* rt, LinP p, uint32_t ksplit_hint, bool commit) {
  SPK_TRY(allow_smem<FMT>(rt));
  const uint32_t tiles = p.n / 16u, groups = p.k / 32u;
  const uint32_t rows = p.m;
  if (FMT == W_INT4 && u4_applies(p, rows, commit)) return launch_u4(rt, p);
  if (commit || rows <= 8u) {
    /* Weight-stationary: as many rows per pass as the activations fit beside the tables. */
    uint32_t ks = plan_ksplit(ksplit_hint, tiles, groups);
    uint32_t per = commit ? 1u : rows;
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
      k_linear_decode<FMT><<<(tiles + 3u) / 4u, 128u * ks, decode_smem(FMT, ks, q.m, p.k), rt->stream>>>(q);
      SPK_TRY(spk_launched(rt, "K03 linear_decode"));
    }
    return SPK_OK;
  }
  const uint64_t ybytes = p.epilogue == SPK_EPI_F32 ? 4 : 2;
  for (uint32_t r = 0; r < rows; r += kSlabRows) {
    LinP q = p;
    q.m = rows - r < kSlabRows ? rows - r : kSlabRows;
    q.x = p.x + (uint64_t)r * p.k;
    q.y = (uint8_t*)p.y + (uint64_t)r * p.n * ybytes;
    q.add = p.add ? p.add + (uint64_t)r * p.n : nullptr;
    const dim3 grid((q.m + kRowsPerBlock - 1u) / kRowsPerBlock, (tiles + 3u) / 4u);
    k_linear_prefill<FMT><<<grid, 256, prefill_smem(), rt->stream>>>(q);
    SPK_TRY(spk_launched(rt, "K04 linear_prefill"));
  }
  return SPK_OK;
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
    k_linear_decode_bf16<<<(p.n + 63u) / 64u, 256, 0, rt->stream>>>(q);
    SPK_TRY(spk_launched(rt, "K03 linear_decode_bf16"));
  }
  return SPK_OK;
}

}  // namespace

/* Shared by K03, K04 and the full head of K13. */
SpkStatus spk_linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what) {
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
  switch (w.format) {
    case SPK_FMT_INT4G32_T16:
      SPK_REQUIRE(rt, w.n % 16u == 0 && w.k % 32u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 296u, "%s: malformed INT4G32_T16 [%u, %u]", what, w.n, w.k);
      return launch_tiles<W_INT4>(rt, p, a->ksplit, commit);
    case SPK_FMT_MXFP8_T16:
      SPK_REQUIRE(rt, w.n % 16u == 0 && w.k % 32u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 528u, "%s: malformed MXFP8_T16 [%u, %u]", what, w.n, w.k);
      return launch_tiles<W_MXFP8>(rt, p, a->ksplit, commit);
    case SPK_FMT_RAW_BF16:
      /* More than 8 rows: the tensor-core GEMM over 16-row "tiles" (the router gate in prefill). */
      if (!commit && a->rows > 8u && w.n % 16u == 0 && w.k % 32u == 0) {
        p.stride = 32ull * w.k;
        return launch_tiles<W_BF16>(rt, p, a->ksplit, commit);
      }
      return launch_bf16(rt, p, commit);
    default:
      return spk_fail(rt, SPK_E_INVALID, "%s: format %u is not a dense linear format", what, w.format);
  }
}

extern "C" SpkStatus spk_k_linear_decode(SpkRt* rt, const SpkLinearArgs* a) {
  SPK_ARGS(rt, a, "K03");
  return spk_linear_launch(rt, a, "K03");
}

extern "C" SpkStatus spk_k_linear_prefill(SpkRt* rt, const SpkLinearArgs* a) {
  SPK_ARGS(rt, a, "K04");
  return spk_linear_launch(rt, a, "K04");
}

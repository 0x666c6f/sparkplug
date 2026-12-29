/* k04_fp8.cu — K04 over a prefill window on the block-scaled FP8 tensor core of sm_121a.
 *
 * An opt-in path (SPK_LINEAR_FP8 in SpkLinearArgs.reserved, `--prefill-fp8`), off by default, and LOSSY:
 * the operation is that of `k_linear_gemm` (k03_linear.cu), y[m] = W · x[m], but the activations are
 * rounded to E4M3 with a scale a row, where K04 multiplies the weights with the BF16 values as they
 * are. The weights are the stored ones, bit for bit, in both formats: no copy of a matrix is made.
 * A row of the output is therefore neither K04's nor K03's, and is outside their parity bound
 * (CUDA_KERNELS.md K04, "The FP8 path").
 *
 * Launches of a call:
 *   k_fp8_quant         x as B operands: a byte a value in the instruction's K order, a scale a row (fp8.cuh)
 *   k_fp8_gemm<…>       the product
 *
 * The GEMM has K04's shape, because what bounds K04 bounds this too: a block is 16 warps, a tile of
 * 16 output rows each, over 18 batches of 8 activation rows whose sums stay in registers for the
 * whole of K. A warp turns each stored group of 32 columns into one A operand and runs it against
 * the block's batches, one MMA a batch where K04 needs two:
 *   MXFP8_T16     two byte permutations a 64-bit load; the stored scale bytes are the instruction's
 *   INT4G32_T16   the codes less their zero points through a table in registers, six permutations a
 *                 register; the group's BF16 scales by four multiply-adds a batch, as in K04
 * A batch's operand of a group is one 8-byte load from shared memory, where cp.async puts the codes
 * of a window as k_fp8_quant wrote them. The rows' scales are applied to the finished sums.
 *
 * The grid is K04's: (row block within a slab, tile group, slab), so the blocks that share weights
 * are neighbours and a slab's operands stay in L2 while every tile group passes over them.
 *
 * The operands of a call lie in scratch that the caller hands to the runtime once (spk_rt_linear_fp8):
 * rows · (K + 16) bytes, written by one launch and read by the next on the same stream. */
#include "common.cuh"

#include "fp8.cuh"
#include "k03_linear.cuh"

namespace {

/* ---- activations as operands ------------------------------------------------------------------- */

struct QuantP {
  const uint32_t* x;    /* BF16 pairs [rows, words] */
  uint8_t* q;           /* rows of fp8::act_stride(k) bytes */
  uint32_t rows, words; /* words = k / 2 */
};

constexpr uint32_t kQuantWarps = 8, kQuantBlocks = 6; /* warps a block, blocks an SM */
constexpr uint32_t kQuantThreads = kQuantWarps * 32u;

/* A block takes a row at a time. First its largest magnitude: every thread over its share of the
 * row's BF16 pairs, the warps through shared memory. Then the codes: lane p of half a warp holds
 * columns 2p and 2p + 1 of a group of 32, pairs p and p + 4 are a register of B (fp8::k_col), so the
 * 8 lanes with p % 8 < 4 write the group's 8 words: registers b0 and b1 of thread p % 4.
 * The row is read twice; the second time it comes from L2. It is the output of the kernel before
 * this one: plain loads, behind the wait.
 *
 * tops[row parity][warp]: a warp that is ahead writes the next row's slot while one behind still
 * reads this row's; nobody is two rows ahead, there is a barrier in every row. */
__global__ void __launch_bounds__(kQuantThreads, kQuantBlocks) k_fp8_quant(QuantP p) {
  spk_pdl_entry();
  __shared__ uint32_t tops[2][kQuantWarps];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, pair = lane & 15u;
  const uint32_t at = 2u * (pair & 3u) + (pair >> 3); /* the word of a group that pairs p and p + 4 make */
  uint32_t turn = 0;
  for (uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x, turn ^= 1u) {
    const uint32_t* xr = p.x + (uint64_t)row * p.words;
    uint32_t top = 0;
    for (uint32_t w = tid; w < p.words; w += kQuantThreads) {
      const uint32_t two = xr[w];
      top = max(top, max(two & 0x7FFFu, (two >> 16) & 0x7FFFu)); /* as integers magnitudes compare like floats, NaN above all */
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    if (lane == 0u) tops[turn][warp] = top;
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kQuantWarps; i++) top = max(top, tops[turn][i]);
    const uint32_t s = fp8::act_scale(top);
    const float f = __uint_as_float(fp8::act_unscale_bits(s)); /* a power of two: the products are exact */
    uint8_t* qr = p.q + (uint64_t)row * fp8::act_stride(p.words * 2u);
    if (tid < fp8::kRowTail / 4u) ((uint32_t*)(qr + p.words * 2u))[tid] = tid ? 0u : s;
    for (uint32_t w = tid; w < p.words; w += kQuantThreads) {
      const uint32_t two = xr[w];
      const uint32_t c = fp8::pack_e4m3(bf16_to_f32((uint16_t)two) * f, bf16_to_f32((uint16_t)(two >> 16)) * f);
      const uint32_t far = __shfl_xor_sync(0xFFFFFFFFu, c, 4);
      if (!(pair & 4u)) ((uint32_t*)qr)[(w >> 4) * 8u + at] = c | (far << 16);
    }
  }
}

/* ---- the GEMM ------------------------------------------------------------------------------------- */

struct Fp8P {
  const uint8_t* w;    /* MXFP8_T16 or INT4G32_T16 tiles */
  uint64_t stride;     /* bytes a tile */
  const uint8_t* q;    /* the activations as operands: rows of fp8::act_stride(k) bytes */
  void* y;             /* BF16 [m, n] */
  const uint16_t* add; /* BF16 [m, n], SPK_EPI_ADD_BF16 */
  uint32_t n, k, m;
  uint32_t slab;       /* row blocks per slab of the grid */
};

enum { F_MX8 = 0, F_I4 = 1 }; /* what the tiles are */

constexpr uint32_t kFp8Warps = 16;                 /* warps, and tiles, a block */
constexpr uint32_t kFp8Threads = kFp8Warps * 32u;
constexpr uint32_t kFp8NB = 18;                    /* batches of 8 activation rows a block */
constexpr uint32_t kFp8Rows = kFp8NB * 8u;
constexpr uint32_t kFp8GW = 8;                     /* groups of 32 columns a window: 256 columns */
constexpr uint32_t kFp8Buf = kFp8NB * kFp8GW * 32u * fp8::kRecord; /* bytes of a window: a record a lane, batch and group */
constexpr uint32_t kFp8Tail = (kFp8Rows + 15u) / 16u * 16u;        /* the scales of the block's rows */
constexpr uint32_t kFp8SlabBytes = 6u << 20;       /* operands a slab of the grid reads: a quarter of L2 (3 to 10 MiB time alike, 16 is slower) */

/* Shared memory: lut, a table of 16 operand bytes for each zero point (INT4) | scr[kFp8Warps], a warp's lines in
 * flight: MXFP8 one of scale bytes (8 groups); INT4 one of scales (4 groups) and one of zero points (16) | tail,
 * the rows' scales | two windows of operands. */
template <uint32_t FMT>
struct Fp8Smem {
  static constexpr uint32_t Lut = FMT == F_I4 ? fp8::kInt4Tables * 4u : 0u;
  static constexpr uint32_t Scr = FMT == F_I4 ? 256u : 128u;
  static constexpr uint32_t Bytes = Lut + kFp8Warps * Scr + kFp8Tail + 2u * kFp8Buf;
  static_assert(Bytes <= kSmemLimit, "the windows of k_fp8_gemm");
};

/* A batch's 8 rows of a tile's 16 outputs from the lanes' registers through the epilogue into Y, as K04's
 * gemm_put. The lane holds outputs g and g + 8 of rows 2t and 2t + 1. Lanes 4 apart trade a row and then hold
 * two neighbouring outputs of one; lanes 8 apart trade a pair and hold four: 8 bytes of BF16.
 * `two` are the scales of the lane's two rows: the sums are those of the codes until here. */
template <uint32_t EPI>
__device__ __forceinline__ void fp8_put(const Fp8P& p, const ClampP& clamp, const float t[4], uint32_t two, uint32_t row, uint32_t n, uint32_t lane) {
  /* The scales of rows 2t and 2t + 1, the low byte the first: registers 0 and 2 are the first row's. */
  const float f0 = __uint_as_float(fp8::act_rescale_bits(two & 255u)), f1 = __uint_as_float(fp8::act_rescale_bits(two >> 8));
  const float c[4] = {t[0] * f0, t[1] * f1, t[2] * f0, t[3] * f1};
  const uint32_t g = lane >> 2;
  const bool odd = g & 1u, up = g & 2u;
  row += 2u * (lane & 3u) + (odd ? 1u : 0u);
  const bool live = row < p.m;
  const uint64_t at = (uint64_t)row * p.n + n;
  if (EPI == SPK_EPI_ADD_BF16) {
    const float s0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? c[0] : c[1], 4), s1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? c[2] : c[3], 4);
    /* Outputs g & 6 and the next, and the same two of the upper half. */
    const float2 lo = odd ? make_float2(s0, c[1]) : make_float2(c[0], s0), hi = odd ? make_float2(s1, c[3]) : make_float2(c[2], s1);
    const float g0 = __shfl_xor_sync(0xFFFFFFFFu, up ? lo.x : hi.x, 8), g1 = __shfl_xor_sync(0xFFFFFFFFu, up ? lo.y : hi.y, 8);
    if (!live) return;
    const uint64_t to = at + (g & 4u) + (up ? 8u : 0u);
    const uint2 ad = *(const uint2*)(p.add + to);
    *(uint2*)((uint16_t*)p.y + to) = make_uint2(pack_bf16(__fadd_rn(up ? g0 : lo.x, bf16_to_f32((uint16_t)ad.x)), __fadd_rn(up ? g1 : lo.y, bf16_to_f32((uint16_t)(ad.x >> 16)))),
                                                pack_bf16(__fadd_rn(up ? hi.x : g0, bf16_to_f32((uint16_t)ad.y)), __fadd_rn(up ? hi.y : g1, bf16_to_f32((uint16_t)(ad.y >> 16)))));
    return;
  }
  const uint32_t w0 = EPI == SPK_EPI_CLAMPED_RELU2_BF16 ? clamped_relu2_pair(c[0], c[1], clamp) : pack_bf16(c[0], c[1]);
  const uint32_t w1 = EPI == SPK_EPI_CLAMPED_RELU2_BF16 ? clamped_relu2_pair(c[2], c[3], clamp) : pack_bf16(c[2], c[3]);
  const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 4), s1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 4);
  const uint32_t lo = odd ? __byte_perm(w0, s0, 0x3276) : __byte_perm(w0, s0, 0x5410), hi = odd ? __byte_perm(w1, s1, 0x3276) : __byte_perm(w1, s1, 0x5410);
  const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, up ? lo : hi, 8);
  if (live) *(uint2*)((uint16_t*)p.y + at + (g & 4u) + (up ? 8u : 0u)) = up ? make_uint2(got, hi) : make_uint2(lo, got);
}

/* A warp's walk along its tile. The lines of the group after the one that runs are in flight while it
 * runs; `group` hands out the A operand of group g and what scales it. */
template <uint32_t FMT>
struct Fp8Tile;

/* MXFP8_T16: the stored bytes are the operand, the stored scale bytes the instruction's. */
template <>
struct Fp8Tile<F_MX8> {
  const unsigned long long* tw;
  unsigned long long q0, q1;
  uint32_t nsc;
  /* The lane's word of line `nl` of the scales, which follow the G · 512 bytes of codes: one pointer serves both. */
  __device__ __forceinline__ const uint32_t* scales(uint32_t G, uint32_t lane, uint32_t nl) const { return (const uint32_t*)(tw + G * 64u) - lane + nl * 32u; }
  __device__ __forceinline__ void open(const uint8_t* tb, uint32_t lane, uint32_t G, bool live) {
    tw = (const unsigned long long*)tb + lane;
    q0 = q1 = 0, nsc = 0;
    if (live) {
      q0 = __ldg(tw);
      q1 = __ldg(tw + 32);
      nsc = __ldg(scales(G, lane, 0));
    }
  }
  /* `sa`: thread 0 of a quad gives the scale of its row, thread 1 that of the row 8 below. */
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, uint32_t* scr, const uint4*, uint32_t a[4], uint32_t& sa, float&, float&) {
    if ((g & 7u) == 0u) {
      __syncwarp();
      scr[lane] = nsc;
      if (g + 8u < G) nsc = __ldg(scales(G, lane, g / 8u + 1u));
    }
    if ((g & 7u) == 0u) __syncwarp();
    const unsigned long long w0 = q0, w1 = q1;
    if (g + 1u < G) {
      q0 = __ldg(tw + (2u * g + 2u) * 32u);
      q1 = __ldg(tw + (2u * g + 3u) * 32u);
    }
    a[0] = __byte_perm((uint32_t)w0, (uint32_t)(w0 >> 32), 0x5410);
    a[1] = __byte_perm((uint32_t)w0, (uint32_t)(w0 >> 32), 0x7632);
    a[2] = __byte_perm((uint32_t)w1, (uint32_t)(w1 >> 32), 0x5410);
    a[3] = __byte_perm((uint32_t)w1, (uint32_t)(w1 >> 32), 0x7632);
    sa = ((const uint8_t*)scr)[(g & 7u) * 16u + (lane >> 2) + 8u * (lane & 1u)];
  }
};

/* INT4G32_T16, as stored: a word of a k-step is four codes of the lane's row (bytes 0 and 2) and four of
 * the row 8 below (bytes 1 and 3), and each row's table of the group's zero point makes of them the
 * four operand bytes of (code − zero point), in registers (fp8.cuh). Exact, so the operand is the
 * stored matrix without its scale: `sl` and `sh` are the group's scales of the two rows, for the
 * kernel to apply to the instruction's sums. A line of scales or zero points that ends past its
 * array is read lane by lane, as K04 reads it. */
template <>
struct Fp8Tile<F_I4> {
  const uint32_t* tw;
  uint32_t n0, n1, nsc, nzp;
  __device__ __forceinline__ void open(const uint8_t* tb, uint32_t lane, uint32_t G, bool live) {
    tw = (const uint32_t*)tb + lane;
    n0 = n1 = nsc = nzp = 0;
    if (live) {
      n0 = __ldg(tw);
      n1 = __ldg(tw + 32);
      if (lane < G * 8u) nsc = __ldg(tw + G * 64u);
      if (lane < G * 2u) nzp = __ldg(tw + G * 72u);
    }
  }
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, uint32_t* scr, const uint4* lut, uint32_t a[4], uint32_t& sa, float& sl, float& sh) {
    const uint32_t r = lane >> 2;
    if ((g & 3u) == 0u) {
      __syncwarp();
      scr[lane] = nsc;
      const uint32_t nl = (g >> 2) + 1u;
      if (nl * 32u + lane < G * 8u) nsc = __ldg(tw + G * 64u + nl * 32u);
    }
    if ((g & 15u) == 0u) {
      scr[32u + lane] = nzp;
      const uint32_t nl = (g >> 4) + 1u;
      if (nl * 32u + lane < G * 2u) nzp = __ldg(tw + G * 72u + nl * 32u);
    }
    if ((g & 3u) == 0u) __syncwarp();
    const uint32_t w0 = n0, w1 = n1;
    if (g + 1u < G) {
      n0 = __ldg(tw + (2u * g + 2u) * 32u);
      n1 = __ldg(tw + (2u * g + 3u) * 32u);
    }
    const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
    const uint4 tl = lut[(zw[0] >> (4u * r)) & 15u], th = lut[(zw[1] >> (4u * r)) & 15u];
    const uint16_t* sc = (const uint16_t*)scr + (g & 3u) * 16u + r;
    sl = bf16_to_f32(sc[0]);
    sh = bf16_to_f32(sc[8]);
    a[0] = fp8::int4_operand(w0, 0x20u, tl);
    a[1] = fp8::int4_operand(w0, 0x31u, th);
    a[2] = fp8::int4_operand(w1, 0x20u, tl);
    a[3] = fp8::int4_operand(w1, 0x31u, th);
    sa = fp8::kUnit;
  }
};

/* One group of a tile against one batch: a record of the window, `b0` and `b1`, is the batch's B operand, whose scale is the unit.
 * MXFP8 adds into the batch's sums, scales and all. INT4 takes the instruction's sum of exact integers
 * times E4M3 into the batch's sums through the group's scales, four multiply-adds as in K04. */
template <uint32_t FMT>
__device__ __forceinline__ void fp8_batch(float tot[4], const uint32_t a[4], uint32_t sa, float sl, float sh, uint32_t b0, uint32_t b1) {
  if (FMT == F_MX8) {
    fp8::mma_mxf8(tot, a, b0, b1, sa, fp8::kUnit);
  } else {
    float c[4];
    fp8::mma_mxf8_new(c, a, b0, b1, sa, fp8::kUnit);
    tot[0] = fmaf(sl, c[0], tot[0]);
    tot[1] = fmaf(sl, c[1], tot[1]);
    tot[2] = fmaf(sh, c[2], tot[2]);
    tot[3] = fmaf(sh, c[3], tot[3]);
  }
}

/* Y[m, n] = epilogue(Σ_k W[n, k] · x̂[m, k]), x̂ the activations as k_fp8_quant rounded them, W the stored matrix:
 * MXFP8_T16, or INT4G32_T16 = Σ_g scale[n, g] · Σ_c (code[n, c] − zp[n, g]) · x̂[m, c].
 *
 * The operands are the output of the launch before this one: they come by cp.async and, the rows' scales, by
 * plain loads, all behind the wait. The weights are nobody's output and come by __ldg. */
template <uint32_t FMT, uint32_t EPI>
__global__ void __launch_bounds__(kFp8Threads, 1) k_fp8_gemm(Fp8P p, ClampP clamp) {
  using S = Fp8Smem<FMT>;
  spk_pdl_entry();
  extern __shared__ uint8_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / 32u;
  const uint64_t qs = fp8::act_stride(p.k);
  uint4* lut = (uint4*)smem;
  uint32_t* scr = (uint32_t*)(smem + S::Lut + warp * S::Scr);
  uint8_t* tail = smem + S::Lut + kFp8Warps * S::Scr;
  uint8_t* xs = tail + kFp8Tail;
  const uint32_t m0 = (blockIdx.z * p.slab + blockIdx.x) * kFp8Rows;
  if (m0 >= p.m) return;
  const uint32_t rows = min(kFp8Rows, p.m - m0), nb_live = (rows + 7u) / 8u;
  const uint32_t tile = blockIdx.y * kFp8Warps + warp;
  const bool live = tile < p.n / 16u;

  Fp8Tile<FMT> wt;
  wt.open(p.w + (uint64_t)(live ? tile : 0u) * p.stride, lane, G, live);
  /* Both are read after the first barrier below. A row past the last has the unit for a scale. */
  if (FMT == F_I4 && tid < fp8::kInt4Tables) ((uint32_t*)lut)[tid] = fp8::int4_table(tid);
  if (tid < kFp8Tail) tail[tid] = tid < rows ? p.q[(uint64_t)(m0 + tid) * qs + p.k] : (uint8_t)fp8::kUnit;

  float tot[kFp8NB][4];
#pragma unroll
  for (uint32_t b = 0; b < kFp8NB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

  /* Window w into buffer w % 2: the codes of the block's rows, 16 bytes a copy, to where lanes
   * 4 (row % 8) + t of batch row / 8 load them, t = 0, 1 or 2, 3. What lies past the rows or past K
   * is zeros and reads nothing. */
  auto issue = [&](uint32_t w) {
    uint8_t* buf = xs + (w % 2u) * kFp8Buf;
    const uint32_t g0 = w * kFp8GW, gw = min(kFp8GW, G - g0);
    for (uint32_t u = tid; u < kFp8Rows * kFp8GW * 2u; u += kFp8Threads) {
      const uint32_t r = u / (kFp8GW * 2u), gl = u / 2u % kFp8GW, h = u & 1u;
      const bool in = r < rows && gl < gw;
      const uint8_t* src = p.q + (uint64_t)(m0 + (in ? r : 0u)) * qs + ((g0 + (in ? gl : 0u)) * 2u + h) * 16u;
      cp_async16z(buf + (((r >> 3) * kFp8GW + gl) * 16u + (r & 7u) * 2u + h) * 16u, src, in ? 16u : 0u);
    }
  };

  const uint32_t nw = (G + kFp8GW - 1u) / kFp8GW;
  issue(0);
  cp_commit();
  for (uint32_t w = 0; w < nw; w++) {
    cp_wait<0>(); /* window w is in, and every warp is done with w − 1, which w + 1 replaces */
    __syncthreads();
    if (w + 1u < nw) issue(w + 1u);
    cp_commit();
    if (live) {
      const uint2* xb = (const uint2*)(xs + (w % 2u) * kFp8Buf) + lane;
      const uint32_t g0 = w * kFp8GW, gw = min(kFp8GW, G - g0);
      for (uint32_t gl = 0; gl < gw; gl++) {
        uint32_t a[4], sa;
        float sl, sh;
        wt.group(g0 + gl, G, lane, scr, lut, a, sa, sl, sh);
        if (nb_live == kFp8NB) { /* a full block, which is nearly every one: no test between the MMAs */
#pragma unroll
          for (uint32_t b = 0; b < kFp8NB; b++) {
            const uint2 r = xb[(b * kFp8GW + gl) * 32u];
            fp8_batch<FMT>(tot[b], a, sa, sl, sh, r.x, r.y);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < kFp8NB; b++) {
            if (b >= nb_live) break;
            const uint2 r = xb[(b * kFp8GW + gl) * 32u];
            fp8_batch<FMT>(tot[b], a, sa, sl, sh, r.x, r.y);
          }
        }
      }
    }
  }

  if (!live) return;
  const uint16_t* two = (const uint16_t*)tail + (lane & 3u); /* rows 2t and 2t + 1 of a batch */
#pragma unroll
  for (uint32_t b = 0; b < kFp8NB; b++) {
    if (b >= nb_live) break;
    fp8_put<EPI>(p, clamp, tot[b], two[b * 4u], m0 + b * 8u, tile * 16u, lane);
  }
}

/* ---- launches --------------------------------------------------------------------------------------- */

template <uint32_t FMT, uint32_t EPI>
SpkStatus launch_gemm(SpkRt* rt, Fp8P p, const ClampP& clamp) {
  constexpr auto kernel = k_fp8_gemm<FMT, EPI>;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fp8Smem<FMT>::Bytes));
    allowed = true;
  }
  const uint32_t blocks = (p.m + kFp8Rows - 1u) / kFp8Rows, fit = kFp8SlabBytes / (uint32_t)fp8::act_stride(p.k) / kFp8Rows;
  p.slab = min(blocks, max(fit, 1u));
  const dim3 grid(p.slab, (p.n / 16u + kFp8Warps - 1u) / kFp8Warps, (blocks + p.slab - 1u) / p.slab);
  spk_launch(rt, kernel, grid, kFp8Threads, Fp8Smem<FMT>::Bytes, p, clamp);
  return spk_launched(rt, "K04 fp8_gemm");
}

template <uint32_t FMT>
SpkStatus launch_format(SpkRt* rt, const Fp8P& p, const ClampP& clamp, uint32_t epilogue) {
  switch (epilogue) {
    case SPK_EPI_CLAMPED_RELU2_BF16: return launch_gemm<FMT, SPK_EPI_CLAMPED_RELU2_BF16>(rt, p, clamp);
    case SPK_EPI_ADD_BF16: return launch_gemm<FMT, SPK_EPI_ADD_BF16>(rt, p, clamp);
    default: return launch_gemm<FMT, SPK_EPI_NONE>(rt, p, clamp);
  }
}

float clamp_of(const SpkLinearArgs* a) { return a->clamp == 0.0f ? 16.0f : a->clamp; }

}  // namespace

/* What the switch covers, a function of the call alone: sparkplug-core has the same rule
 * (`SpkLinearArgs::takes_fp8`), and its reference computes a call it holds for by the FP8 path's arithmetic.
 * tests/launchers.rs holds the two rules to each other. */
bool spk_linear_fp8_takes(const SpkLinearArgs* a) {
  const SpkWeight& w = a->w;
  if (!(a->reserved & SPK_LINEAR_FP8) || a->row_sel != SPK_ROWS_ALL) return false;
  if (w.format != SPK_FMT_INT4G32_T16 && w.format != SPK_FMT_MXFP8_T16) return false;
  if (w.n < SPK_FP8_MIN_N || w.n % 16u != 0 || w.k == 0 || w.k % 64u != 0) return false;
  /* Four outputs, and their addends, move as 8 bytes. */
  if ((((uintptr_t)a->y | (uintptr_t)a->add) & 7u) != 0) return false;
  ClampP c;
  switch (a->epilogue) {
    case SPK_EPI_NONE: return true;
    case SPK_EPI_ADD_BF16: return a->add != nullptr;
    case SPK_EPI_CLAMPED_RELU2_BF16: return c.set(clamp_of(a));
    default: return false;
  }
}

/* A call that spk_linear_fp8_takes holds for and K04's launcher has found well formed. */
SpkStatus spk_linear_fp8(SpkRt* rt, const SpkLinearArgs* a) {
  const SpkWeight& w = a->w;
  const uint64_t need = (uint64_t)a->rows * fp8::act_stride(w.k);
  SPK_REQUIRE(rt, rt->fp8_q && need <= rt->fp8_bytes, "K04 fp8: %u rows of K = %u need %llu bytes of operands, the runtime has %llu (spk_rt_linear_fp8)", a->rows, w.k,
              (unsigned long long)need, (unsigned long long)rt->fp8_bytes);
  SPK_REQUIRE(rt, !rt->forked, "K04 fp8: inside a fork, where two lanes would share the operands");
  QuantP qp;
  qp.x = (const uint32_t*)a->x, qp.q = (uint8_t*)rt->fp8_q, qp.rows = a->rows, qp.words = w.k / 2u;
  const uint32_t cap = (uint32_t)(rt->sm_count > 0 ? rt->sm_count : 1) * kQuantBlocks;
  spk_launch(rt, k_fp8_quant, a->rows < cap ? a->rows : cap, kQuantThreads, 0, qp);
  SPK_TRY(spk_launched(rt, "K04 fp8_quant"));
  Fp8P p;
  p.w = (const uint8_t*)w.dev, p.stride = w.stride_bytes, p.q = (const uint8_t*)rt->fp8_q, p.y = a->y, p.add = (const uint16_t*)a->add;
  p.n = w.n, p.k = w.k, p.m = a->rows, p.slab = 1;
  ClampP clamp;
  clamp.set(clamp_of(a));
  return w.format == SPK_FMT_INT4G32_T16 ? launch_format<F_I4>(rt, p, clamp, a->epilogue) : launch_format<F_MX8>(rt, p, clamp, a->epilogue);
}

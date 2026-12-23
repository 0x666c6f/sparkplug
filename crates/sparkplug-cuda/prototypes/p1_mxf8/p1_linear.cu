/* p1_linear.cu — K04 over a prefill window on the block-scaled FP8 tensor core of sm_121a.
 *
 * PROTOTYPE, not part of the build. See ../README.md.
 *
 * The operation is that of k03_linear.cu's `k_linear_gemm` for the tiled formats, y[m] = W · x[m], with
 * one difference that makes it another result: the activations are E4M3 with a scale a row, where K04
 * multiplies the weights with the BF16 values as they are. The weights are the stored ones, bit for
 * bit, in both formats: no copy of a matrix is made.
 *
 * Launches:
 *   k_mxf8_quant        x as B operands: a byte a value in the instruction's K order, a scale a row (mxf8.cuh)
 *   k_mxf8_gemm<…>      the product
 *
 * The GEMM has K04's shape, because what bounds K04 bounds this too: a block is 16 warps, a tile of
 * 16 output rows each, over NB batches of 8 activation rows whose sums stay in registers for the
 * whole of K. A warp turns each stored group of 32 columns into one A operand and runs it against
 * the block's NB batches, one MMA a batch where K04 needs two:
 *   MXFP8_T16     two byte permutations a 64-bit load; the stored scale bytes are the instruction's
 *   INT4G32_T16   the codes less their zero points through a table in registers, six permutations a
 *                 register; the group's BF16 scales by four multiply-adds a batch, as in K04
 * A batch's operand of a group is one 8-byte load from shared memory, where cp.async puts the codes
 * of a window as k_mxf8_quant wrote them. The rows' scales are applied to the finished sums.
 *
 * The grid is K04's: (row block within a slab, tile group, slab), so the blocks that share weights
 * are neighbours and a slab's activations stay in L2 while every tile group passes over them. */
#include "common.cuh"

#include "mxf8.cuh"
#include "p1_linear.h"

namespace {

/* ---- activations as operands ------------------------------------------------------------------- */

struct QuantP {
  const uint32_t* x; /* BF16 pairs [rows, words] */
  uint8_t* q;        /* rows of p8::act_stride(k) bytes */
  uint32_t rows, words; /* words = k / 2 */
};

constexpr uint32_t kQuantWarps = 8, kQuantBlocks = 6; /* warps a block, blocks an SM */
constexpr uint32_t kQuantThreads = kQuantWarps * 32u;

/* A block takes a row at a time. First its largest magnitude: every thread over its share of the
 * row's BF16 pairs, the warps through shared memory. Then the codes: lane p of half a warp holds
 * columns 2p and 2p + 1 of a group of 32, pairs p and p + 4 are a register of B (p8::k_col), so the
 * 8 lanes with p % 8 < 4 write the group's 8 words: registers b0 and b1 of thread p % 4.
 * The row is read twice; the second time it comes from L2.
 *
 * tops[row parity][warp]: a warp that is ahead writes the next row's slot while one behind still
 * reads this row's; nobody is two rows ahead, there is a barrier in every row. */
__global__ void __launch_bounds__(kQuantThreads, kQuantBlocks) k_mxf8_quant(QuantP p) {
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
    const uint32_t s = p8::act_scale(top);
    const float f = __uint_as_float(p8::act_unscale_bits(s)); /* a power of two: the products are exact */
    uint8_t* qr = p.q + (uint64_t)row * p8::act_stride(p.words * 2u);
    if (tid < p8::kRowTail / 4u) ((uint32_t*)(qr + p.words * 2u))[tid] = tid ? 0u : s;
    for (uint32_t w = tid; w < p.words; w += kQuantThreads) {
      const uint32_t two = xr[w];
      const uint32_t c = p8::pack_e4m3(bf16_to_f32((uint16_t)two) * f, bf16_to_f32((uint16_t)(two >> 16)) * f);
      const uint32_t far = __shfl_xor_sync(0xFFFFFFFFu, c, 4);
      if (!(pair & 4u)) ((uint32_t*)qr)[(w >> 4) * 8u + at] = c | (far << 16);
    }
  }
}

/* ---- the GEMM ------------------------------------------------------------------------------------- */

struct GemmP {
  const uint8_t* w; /* MXFP8_T16 or INT4G32_T16 tiles */
  uint64_t stride;  /* bytes a tile */
  const uint8_t* q; /* the activations as operands: rows of p8::act_stride(k) bytes */
  void* y;          /* BF16 or FP32 [m, n] */
  uint32_t n, k, m;
  uint32_t slab;    /* row blocks per slab of the grid */
};

enum { W_MX8 = 0, W_I4 = 1 }; /* what the tiles are */

constexpr uint32_t kWarps = 16;                  /* warps, and tiles, a block */
constexpr uint32_t kThreads = kWarps * 32u;
constexpr uint32_t kSlabBytes = 6u << 20;        /* operands a slab of the grid reads: a quarter of L2 (3 to 10 MiB time alike, 16 is slower) */
constexpr uint32_t kSmemMost = 101376;           /* what one block may take (CUDA_KERNELS.md §1) */

template <uint32_t FMT, uint32_t NB, uint32_t KW, uint32_t NBUF>
struct Cut {
  static constexpr uint32_t Rows = NB * 8u, GW = KW / 32u;
  static constexpr uint32_t Buf = NB * GW * 32u * p8::kRecord; /* bytes of a window: a record a lane, batch and group */
  static constexpr uint32_t Lut = FMT == W_I4 ? p8::kInt4Tables * 4u : 0u; /* a table of operands for each zero point */
  /* A warp's lines in flight: MXFP8 one of scale bytes (8 groups); INT4 one of scales (4 groups) and one of zero points (16). */
  static constexpr uint32_t Scr = FMT == W_I4 ? 256u : 128u;
  static constexpr uint32_t Tail = (Rows + 15u) / 16u * 16u;   /* the scales of the block's rows */
  static constexpr uint32_t Smem = Lut + kWarps * Scr + Tail + NBUF * Buf;
  static_assert(KW % 32u == 0 && (NBUF == 1u || NBUF == 2u) && Smem <= kSmemMost, "windows of k_mxf8_gemm");
};

/* Two sums as a pair of BF16, round to nearest even, the first in the low half. The instruction saturates, so a
 * NaN takes the scalar path (f32_to_bf16 of common.cuh), which keeps it a NaN. */
__device__ __forceinline__ uint32_t pair_bf16(float lo, float hi) {
  if (lo != lo || hi != hi) return (uint32_t)f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16);
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

/* A batch's 8 rows of a tile's 16 outputs from the lanes' registers into Y. The lane holds outputs g
 * and g + 8 of rows 2t and 2t + 1. Lanes 4 apart trade a row and then hold two neighbouring outputs
 * of one; lanes 8 apart trade a pair and hold four: 8 bytes of BF16. FP32 makes do with the first trade.
 * `two` are the scales of the lane's two rows: the sums are those of the codes until here. */
template <uint32_t EPI>
__device__ __forceinline__ void put(const GemmP& p, const float t[4], uint32_t two, uint32_t row, uint32_t n, uint32_t lane) {
  /* The scales of rows 2t and 2t + 1, the low byte the first: registers 0 and 2 are the first row's. */
  const float f0 = __uint_as_float(p8::act_rescale_bits(two & 255u)), f1 = __uint_as_float(p8::act_rescale_bits(two >> 8));
  const float c[4] = {t[0] * f0, t[1] * f1, t[2] * f0, t[3] * f1};
  const uint32_t g = lane >> 2;
  const bool odd = g & 1u, up = g & 2u;
  row += 2u * (lane & 3u) + (odd ? 1u : 0u);
  const bool live = row < p.m;
  const uint64_t at = (uint64_t)row * p.n + n;
  if (EPI == SPK_EPI_F32) {
    const float s0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? c[0] : c[1], 4), s1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? c[2] : c[3], 4);
    if (!live) return;
    float2* const y = (float2*)((float*)p.y + at + (g & 6u));
    y[0] = odd ? make_float2(s0, c[1]) : make_float2(c[0], s0);
    y[4] = odd ? make_float2(s1, c[3]) : make_float2(c[2], s1);
    return;
  }
  const uint32_t w0 = pair_bf16(c[0], c[1]), w1 = pair_bf16(c[2], c[3]);
  const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 4), s1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 4);
  const uint32_t lo = odd ? __byte_perm(w0, s0, 0x3276) : __byte_perm(w0, s0, 0x5410), hi = odd ? __byte_perm(w1, s1, 0x3276) : __byte_perm(w1, s1, 0x5410);
  const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, up ? lo : hi, 8);
  if (live) *(uint2*)((uint16_t*)p.y + at + (g & 4u) + (up ? 8u : 0u)) = up ? make_uint2(got, hi) : make_uint2(lo, got);
}

/* A warp's walk along its tile. The lines of the group after the one that runs are in flight while it
 * runs; `group` hands out the A operand of group g and what scales it. `more` is false where a
 * diagnostic cut reads the first group only. */
template <uint32_t FMT>
struct Tile;

/* MXFP8_T16: the stored bytes are the operand, the stored scale bytes the instruction's. */
template <>
struct Tile<W_MX8> {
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
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, uint32_t* scr, const uint4*, bool more, uint32_t a[4], uint32_t& sa, float&, float&) {
    if ((g & 7u) == 0u) {
      scr[lane] = nsc;
      if (g + 8u < G && more) nsc = __ldg(scales(G, lane, g / 8u + 1u));
    }
    const unsigned long long w0 = q0, w1 = q1;
    if (g + 1u < G && more) {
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
 * four operand bytes of (code − zero point), in registers (mxf8.cuh). Exact, so the operand is the
 * stored matrix without its scale: `sl` and `sh` are the group's scales of the two rows, for the
 * kernel to apply to the instruction's sums. A line of scales or zero points that ends past its
 * array is read lane by lane, as K04 reads it. */
template <>
struct Tile<W_I4> {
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
  __device__ __forceinline__ void group(uint32_t g, uint32_t G, uint32_t lane, uint32_t* scr, const uint4* lut, bool more, uint32_t a[4], uint32_t& sa, float& sl, float& sh) {
    const uint32_t r = lane >> 2;
    if ((g & 3u) == 0u) {
      scr[lane] = nsc;
      const uint32_t nl = (g >> 2) + 1u;
      if (nl * 32u + lane < G * 8u && more) nsc = __ldg(tw + G * 64u + nl * 32u);
    }
    if ((g & 15u) == 0u) {
      scr[32u + lane] = nzp;
      const uint32_t nl = (g >> 4) + 1u;
      if (nl * 32u + lane < G * 2u && more) nzp = __ldg(tw + G * 72u + nl * 32u);
    }
    const uint32_t w0 = n0, w1 = n1;
    if (g + 1u < G && more) {
      n0 = __ldg(tw + (2u * g + 2u) * 32u);
      n1 = __ldg(tw + (2u * g + 3u) * 32u);
    }
    const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
    const uint4 tl = lut[(zw[0] >> (4u * r)) & 15u], th = lut[(zw[1] >> (4u * r)) & 15u];
    const uint16_t* sc = (const uint16_t*)scr + (g & 3u) * 16u + r;
    sl = bf16_to_f32(sc[0]);
    sh = bf16_to_f32(sc[8]);
    a[0] = p8::int4_operand(w0, 0x20u, tl);
    a[1] = p8::int4_operand(w0, 0x31u, th);
    a[2] = p8::int4_operand(w1, 0x20u, tl);
    a[3] = p8::int4_operand(w1, 0x31u, th);
    sa = p8::kUnit;
  }
};

/* One group of a tile against one batch: a record of the window is the batch's B operand, whose scale is the unit.
 * MXFP8 adds into the batch's sums, scales and all. INT4 takes the instruction's sum of exact integers
 * times E4M3 into the batch's sums through the group's scales, four multiply-adds as in K04. */
template <uint32_t FMT>
__device__ __forceinline__ void batch(float tot[4], const uint32_t a[4], uint32_t sa, float sl, float sh, const uint2 r) {
  if (FMT == W_MX8) {
    p8::mma_mxf8(tot, a, r.x, r.y, sa, p8::kUnit);
  } else {
    float c[4];
    p8::mma_mxf8_new(c, a, r.x, r.y, sa, p8::kUnit);
    tot[0] = fmaf(sl, c[0], tot[0]);
    tot[1] = fmaf(sl, c[1], tot[1]);
    tot[2] = fmaf(sh, c[2], tot[2]);
    tot[3] = fmaf(sh, c[3], tot[3]);
  }
}

/* Y[m, n] = Σ_k W[n, k] · x̂[m, k], x̂ the activations as k_mxf8_quant rounded them, W the stored matrix:
 * MXFP8_T16, or INT4G32_T16 = Σ_g scale[n, g] · Σ_c (code[n, c] − zp[n, g]) · x̂[m, c].
 *
 * Shared memory: lut[16], a table of 16 operand bytes for each zero point (INT4) | scr[kWarps][Scr] |
 * tail[Rows], the rows' scales | NBUF windows of NB · GW · 32 records.
 *
 * DIAG leaves work out to time what it costs, and makes y wrong: bit 0 the reads of W after the first group,
 * bit 1 the staging of activations after the second window (SPK_P8_DIAG_* of p1_linear.h). */
template <uint32_t FMT, uint32_t EPI, uint32_t NB, uint32_t KW, uint32_t NBUF, uint32_t DIAG = 0>
__global__ void __launch_bounds__(kThreads, 1) k_mxf8_gemm(GemmP p) {
  using X = Cut<FMT, NB, KW, NBUF>;
  spk_pdl_entry();
  extern __shared__ uint8_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / 32u;
  const uint64_t qs = p8::act_stride(p.k);
  uint4* lut = (uint4*)smem;
  uint32_t* scr = (uint32_t*)(smem + X::Lut + warp * X::Scr);
  uint8_t* tail = smem + X::Lut + kWarps * X::Scr;
  uint8_t* xs = tail + X::Tail;
  const uint32_t m0 = (blockIdx.z * p.slab + blockIdx.x) * X::Rows;
  if (m0 >= p.m) return;
  const uint32_t rows = min(X::Rows, p.m - m0), nb_live = (rows + 7u) / 8u;
  const uint32_t tile = blockIdx.y * kWarps + warp;
  const bool live = tile < p.n / 16u;

  Tile<FMT> wt;
  wt.open(p.w + (uint64_t)(live ? tile : 0u) * p.stride, lane, G, live);
  /* Both are read after the first barrier below. A row past the last has the unit for a scale. */
  if (FMT == W_I4 && tid < p8::kInt4Tables) ((uint32_t*)lut)[tid] = p8::int4_table(tid);
  if (tid < X::Tail) tail[tid] = tid < rows ? __ldg(p.q + (uint64_t)(m0 + tid) * qs + p.k) : (uint8_t)p8::kUnit;

  float tot[NB][4];
#pragma unroll
  for (uint32_t b = 0; b < NB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

  /* Window w into buffer w % NBUF: the codes of the block's rows, 16 bytes a copy, to where lanes
   * 4 (row % 8) + t of batch row / 8 load them, t = 0, 1 or 2, 3. What lies past the rows or past K
   * is zeros and reads nothing. */
  auto issue = [&](uint32_t w) {
    uint8_t* buf = xs + (w % NBUF) * X::Buf;
    const uint32_t g0 = w * X::GW, gw = min(X::GW, G - g0);
    for (uint32_t u = tid; u < X::Rows * X::GW * 2u; u += kThreads) {
      const uint32_t r = u / (X::GW * 2u), gl = u / 2u % X::GW, h = u & 1u;
      const bool in = r < rows && gl < gw;
      const uint8_t* src = p.q + (uint64_t)(m0 + (in ? r : 0u)) * qs + ((g0 + (in ? gl : 0u)) * 2u + h) * 16u;
      cp_async16z(buf + (((r >> 3) * X::GW + gl) * 16u + (r & 7u) * 2u + h) * 16u, src, in ? 16u : 0u);
    }
  };

  const uint32_t nw = (G + X::GW - 1u) / X::GW;
  if (NBUF == 2u) {
    issue(0);
    cp_commit();
  }
  for (uint32_t w = 0; w < nw; w++) {
    if (NBUF == 1u) {
      issue(w);
      cp_commit();
    }
    cp_wait<0>(); /* window w is in, and (two buffers) every warp is done with w − 1, which w + 1 replaces */
    __syncthreads();
    if (NBUF == 2u) {
      if (w + 1u < nw && !((DIAG & 2u) && w >= 1u)) issue(w + 1u);
      cp_commit();
    }
    if (live) {
      const uint2* xb = (const uint2*)(xs + (w % NBUF) * X::Buf) + lane;
      const uint32_t g0 = w * X::GW, gw = min(X::GW, G - g0);
      for (uint32_t gl = 0; gl < gw; gl++) {
        uint32_t a[4], sa;
        float sl, sh;
        wt.group(g0 + gl, G, lane, scr, lut, !(DIAG & 1u), a, sa, sl, sh);
        if (nb_live == NB) { /* a full block, which is nearly every one: no test between the MMAs */
#pragma unroll
          for (uint32_t b = 0; b < NB; b++) batch<FMT>(tot[b], a, sa, sl, sh, xb[(b * X::GW + gl) * 32u]);
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; b++) {
            if (b >= nb_live) break;
            batch<FMT>(tot[b], a, sa, sl, sh, xb[(b * X::GW + gl) * 32u]);
          }
        }
      }
    }
    if (NBUF == 1u && w + 1u < nw) __syncthreads(); /* the next window takes the place of this one */
  }

  if (!live) return;
  const uint16_t* two = (const uint16_t*)tail + (lane & 3u); /* rows 2t and 2t + 1 of a batch */
#pragma unroll
  for (uint32_t b = 0; b < NB; b++) {
    if (b >= nb_live) break;
    put<EPI>(p, tot[b], two[b * 4u], m0 + b * 8u, tile * 16u, lane);
  }
}

/* ---- launches --------------------------------------------------------------------------------------- */

template <uint32_t FMT, uint32_t EPI, uint32_t NB, uint32_t KW, uint32_t NBUF, uint32_t DIAG = 0>
SpkStatus launch_gemm(SpkRt* rt, GemmP p) {
  using X = Cut<FMT, NB, KW, NBUF>;
  constexpr auto kernel = k_mxf8_gemm<FMT, EPI, NB, KW, NBUF, DIAG>;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)X::Smem));
    allowed = true;
  }
  const uint32_t blocks = (p.m + X::Rows - 1u) / X::Rows, fit = kSlabBytes / (uint32_t)p8::act_stride(p.k) / X::Rows;
  p.slab = min(blocks, max(fit, 1u));
  const dim3 grid(p.slab, (p.n / 16u + kWarps - 1u) / kWarps, (blocks + p.slab - 1u) / p.slab);
  spk_launch(rt, kernel, grid, kThreads, X::Smem, p);
  return spk_launched(rt, "P1 mxf8 gemm");
}

template <uint32_t FMT, uint32_t EPI>
SpkStatus launch_profile(SpkRt* rt, const GemmP& p, uint32_t profile) {
  switch (profile) {
    case SPK_P8_B18_W128_2: return launch_gemm<FMT, EPI, 18, 128, 2>(rt, p);
    case SPK_P8_B18_W256_2: return launch_gemm<FMT, EPI, 18, 256, 2>(rt, p);
    case SPK_P8_B24_W128_2: return launch_gemm<FMT, EPI, 24, 128, 2>(rt, p);
    case SPK_P8_B12_W128_2: return launch_gemm<FMT, EPI, 12, 128, 2>(rt, p);
    case SPK_P8_DIAG_WEIGHTS: return launch_gemm<FMT, EPI, 18, 128, 2, 1>(rt, p);
    case SPK_P8_DIAG_WINDOWS: return launch_gemm<FMT, EPI, 18, 128, 2, 2>(rt, p);
    case SPK_P8_DIAG_BOTH: return launch_gemm<FMT, EPI, 18, 128, 2, 3>(rt, p);
  }
  return spk_fail(rt, SPK_E_UNSUPPORTED, "P1 mxf8: profile %u", profile);
}

}  // namespace

extern "C" SpkStatus spk_p1_mxf8_quant(SpkRt* rt, const void* x, uint32_t rows, uint32_t k, void* q) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, x && q && rows > 0 && k > 0 && k % 64u == 0, "P1 mxf8 quant: null buffers, or K = %u is not a multiple of 64", k);
  SPK_REQUIRE(rt, (((uintptr_t)x | (uintptr_t)q) & 15u) == 0, "P1 mxf8 quant: x and q must be aligned to 16 bytes");
  QuantP p;
  p.x = (const uint32_t*)x, p.q = (uint8_t*)q, p.rows = rows, p.words = k / 2u;
  const uint32_t cap = (uint32_t)rt->sm_count * kQuantBlocks;
  spk_launch(rt, k_mxf8_quant, rows < cap ? rows : cap, kQuantThreads, 0, p);
  return spk_launched(rt, "P1 mxf8 quant");
}

extern "C" SpkStatus spk_p1_mxf8_linear(SpkRt* rt, const SpkLinearArgs* a, const void* q, uint32_t profile) {
  SPK_ARGS(rt, a, "P1 mxf8");
  const SpkWeight& w = a->w;
  const bool i4 = w.format == SPK_FMT_INT4G32_T16;
  SPK_REQUIRE(rt, w.dev && q && a->y && a->rows > 0, "P1 mxf8: null weight, operands or output");
  SPK_REQUIRE(rt, (i4 || w.format == SPK_FMT_MXFP8_T16) && w.n > 0 && w.n % 16u == 0 && w.k > 0 && w.k % 64u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * (i4 ? 296u : 528u),
              "P1 mxf8: not an MXFP8_T16 or INT4G32_T16 matrix [%u, %u] with K a multiple of 64", w.n, w.k);
  SPK_REQUIRE(rt, a->epilogue == SPK_EPI_NONE || a->epilogue == SPK_EPI_F32, "P1 mxf8: epilogue %u", a->epilogue);
  /* Codes by 8 bytes (INT4: 4), records by 16, four outputs of BF16 or two of FP32 by 8. */
  SPK_REQUIRE(rt, (((uintptr_t)w.dev | w.stride_bytes) & (i4 ? 3u : 7u)) == 0 && ((uintptr_t)a->y & 7u) == 0 && ((uintptr_t)q & 15u) == 0 && w.n % 4u == 0, "P1 mxf8: misaligned tiles, operands or output");
  GemmP p;
  p.w = (const uint8_t*)w.dev, p.stride = w.stride_bytes, p.q = (const uint8_t*)q, p.y = a->y;
  p.n = w.n, p.k = w.k, p.m = a->rows, p.slab = 1;
  if (i4) return a->epilogue == SPK_EPI_F32 ? launch_profile<W_I4, SPK_EPI_F32>(rt, p, profile) : launch_profile<W_I4, SPK_EPI_NONE>(rt, p, profile);
  return a->epilogue == SPK_EPI_F32 ? launch_profile<W_MX8, SPK_EPI_F32>(rt, p, profile) : launch_profile<W_MX8, SPK_EPI_NONE>(rt, p, profile);
}

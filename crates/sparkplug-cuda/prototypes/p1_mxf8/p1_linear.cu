/* p1_linear.cu — K04 over a prefill window on the block-scaled FP8 tensor core of sm_121a.
 *
 * PROTOTYPE, not part of the build. See ../README.md.
 *
 * The operation is that of k03_linear.cu's `k_linear_gemm` for SPK_FMT_MXFP8_T16, y[m] = W · x[m], with
 * one difference that makes it another result: the activations are E4M3 with a scale per 32 columns,
 * where K04 multiplies the weights with the BF16 values as they are.
 *
 * Launches:
 *   k_mxf8_quant        x as B operands: codes in the instruction's K order, and scales (mxf8.cuh)
 *   k_mxf8_gemm<…>      the product
 *
 * The GEMM has K04's shape, because what bounds K04 bounds this too: a block is 16 warps, a tile of
 * 16 output rows each, over NB batches of 8 activation rows whose sums stay in registers for the
 * whole of K. A warp turns each stored group of 32 columns into one A operand — two byte
 * permutations a 64-bit load, no table, no conversion — and runs it against the block's NB batches:
 * one MMA a batch where K04 needs two and four multiply-adds for the scales, which the instruction
 * applies itself. A batch's operands of a group are one 16-byte load from shared memory, where
 * cp.async puts the records of a window as k_mxf8_quant wrote them.
 *
 * The grid is K04's: (row block within a slab, tile group, slab), so the blocks that share weights
 * are neighbours and a slab's activations stay in L2 while every tile group passes over them. */
#include "common.cuh"

#include "mxf8.cuh"
#include "p1_linear.h"

namespace {

/* ---- activations as operands ------------------------------------------------------------------- */

struct QuantP {
  const uint32_t* x; /* BF16 pairs [rows, k / 2] */
  uint32_t* q;       /* records, 16 words per 32 columns */
  uint64_t units;    /* lines of 64 columns: rows · k / 64 */
};

constexpr uint32_t kQuantWarps = 8, kQuantBlocks = 6; /* warps a block, blocks an SM */

/* A warp takes a line of 64 columns, half a warp a group of 32: lane p of the half holds columns
 * 2p and 2p + 1. Pairs p and p + 4 are a register of B (p8::k_col), so the 16 lanes of a group write
 * its 16 words: four records of {b0, b1, scale, 0}. */
__global__ void __launch_bounds__(kQuantWarps * 32, kQuantBlocks) k_mxf8_quant(QuantP p) {
  spk_pdl_entry();
  const uint32_t lane = threadIdx.x & 31u, pair = lane & 15u, quarter = pair >> 2;
  /* Where a lane's word goes: b0, the scale, b1, the padding of record pair % 4. */
  const uint32_t at = (lane & 16u) + 4u * (pair & 3u) + ((0x3120u >> (4u * quarter)) & 3u);
  for (uint64_t u = (uint64_t)blockIdx.x * kQuantWarps + (threadIdx.x >> 5); u < p.units; u += (uint64_t)gridDim.x * kQuantWarps) {
    const uint32_t two = p.x[u * 32u + lane];
    uint32_t top = max(two & 0x7FFFu, (two >> 16) & 0x7FFFu); /* as integers magnitudes compare like floats, NaN above all */
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    const uint32_t s = p8::act_scale(top);
    const float f = __uint_as_float(p8::act_unscale_bits(s)); /* a power of two: the products are exact */
    const uint32_t c = p8::pack_e4m3(bf16_to_f32((uint16_t)two) * f, bf16_to_f32((uint16_t)(two >> 16)) * f);
    const uint32_t far = __shfl_xor_sync(0xFFFFFFFFu, c, 4);
    p.q[u * 32u + at] = (quarter & 1u) ? (quarter == 1u ? s : 0u) : (c | (far << 16));
  }
}

/* ---- the GEMM ------------------------------------------------------------------------------------- */

struct GemmP {
  const uint8_t* w; /* MXFP8_T16 tiles */
  uint64_t stride;  /* bytes a tile */
  const uint8_t* q; /* the records of the activations */
  void* y;          /* BF16 or FP32 [m, n] */
  uint32_t n, k, m;
  uint32_t slab;    /* row blocks per slab of the grid */
};

constexpr uint32_t kWarps = 16;                  /* warps, and tiles, a block */
constexpr uint32_t kThreads = kWarps * 32u;
constexpr uint32_t kSlabBytes = 6u << 20;        /* records a slab of the grid reads: a quarter of L2, as K04 */
constexpr uint32_t kSmemMost = 101376;           /* what one block may take (CUDA_KERNELS.md §1) */

template <uint32_t NB, uint32_t KW, uint32_t NBUF>
struct Cut {
  static constexpr uint32_t Rows = NB * 8u, GW = KW / 32u;
  static constexpr uint32_t Buf = NB * GW * 32u * p8::kRecord; /* bytes of a window: a record a lane, batch and group */
  static constexpr uint32_t Scr = 128u;                         /* a warp's line of scale bytes: 8 groups */
  static constexpr uint32_t Smem = kWarps * Scr + NBUF * Buf;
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
 * of one; lanes 8 apart trade a pair and hold four: 8 bytes of BF16. FP32 makes do with the first trade. */
template <uint32_t EPI>
__device__ __forceinline__ void put(const GemmP& p, const float c[4], uint32_t row, uint32_t n, uint32_t lane) {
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

/* Y[m, n] = Σ_k W[n, k] · x̂[m, k], x̂ the activations as k_mxf8_quant rounded them.
 *
 * Shared memory: scr[kWarps][128] | NBUF windows of NB · GW · 32 records.
 *
 * DIAG leaves work out to time what it costs, and makes y wrong: bit 0 the reads of W after the first group,
 * bit 1 the staging of activations after the second window (SPK_P8_DIAG_* of p1_linear.h). */
template <uint32_t EPI, uint32_t NB, uint32_t KW, uint32_t NBUF, uint32_t DIAG = 0>
__global__ void __launch_bounds__(kThreads, 1) k_mxf8_gemm(GemmP p) {
  using X = Cut<NB, KW, NBUF>;
  spk_pdl_entry();
  extern __shared__ uint8_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / 32u;
  uint32_t* scr = (uint32_t*)(smem + warp * X::Scr);
  uint8_t* xs = smem + kWarps * X::Scr;
  const uint32_t m0 = (blockIdx.z * p.slab + blockIdx.x) * X::Rows;
  if (m0 >= p.m) return;
  const uint32_t rows = min(X::Rows, p.m - m0), nb_live = (rows + 7u) / 8u;
  const uint32_t tile = blockIdx.y * kWarps + warp;
  const bool live = tile < p.n / 16u;

  /* The lane's words of the tile: codes of the group after the one that runs, and the next line of scales. */
  const uint8_t* tb = p.w + (uint64_t)(live ? tile : 0u) * p.stride;
  const unsigned long long* tw = (const unsigned long long*)tb + lane;
  const uint32_t* ts = (const uint32_t*)(tb + (uint64_t)G * 512u) + lane;
  unsigned long long q0 = 0, q1 = 0;
  uint32_t nsc = 0;
  if (live) {
    q0 = __ldg(tw);
    q1 = __ldg(tw + 32);
    nsc = __ldg(ts);
  }

  float tot[NB][4];
#pragma unroll
  for (uint32_t b = 0; b < NB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

  /* Window w into buffer w % NBUF: the records of the block's rows, to where lane 4 (row % 8) + t of
   * batch row / 8 loads them. What lies past the rows or past K is zeros and reads nothing. */
  auto issue = [&](uint32_t w) {
    uint8_t* buf = xs + (w % NBUF) * X::Buf;
    const uint32_t g0 = w * X::GW, gw = min(X::GW, G - g0);
    for (uint32_t u = tid; u < X::Rows * X::GW * 4u; u += kThreads) {
      const uint32_t r = u / (X::GW * 4u), gl = u / 4u % X::GW, t = u & 3u;
      const bool in = r < rows && gl < gw;
      const uint8_t* src = p.q + (((uint64_t)(m0 + (in ? r : 0u)) * G + g0 + (in ? gl : 0u)) * 4u + t) * p8::kRecord;
      cp_async16z(buf + (((r >> 3) * X::GW + gl) * 32u + (r & 7u) * 4u + t) * p8::kRecord, src, in ? 16u : 0u);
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
      const uint4* xb = (const uint4*)(xs + (w % NBUF) * X::Buf) + lane;
      const uint32_t g0 = w * X::GW, gw = min(X::GW, G - g0);
      for (uint32_t gl = 0; gl < gw; gl++) {
        const uint32_t g = g0 + gl;
        if ((g & 7u) == 0u) {
          scr[lane] = nsc;
          if (g + 8u < G && !(DIAG & 1u)) nsc = __ldg(ts + (g / 8u + 1u) * 32u);
        }
        const unsigned long long w0 = q0, w1 = q1;
        if (g + 1u < G && !(DIAG & 1u)) {
          q0 = __ldg(tw + (2u * g + 2u) * 32u);
          q1 = __ldg(tw + (2u * g + 3u) * 32u);
        }
        uint32_t a[4];
        a[0] = __byte_perm((uint32_t)w0, (uint32_t)(w0 >> 32), 0x5410);
        a[1] = __byte_perm((uint32_t)w0, (uint32_t)(w0 >> 32), 0x7632);
        a[2] = __byte_perm((uint32_t)w1, (uint32_t)(w1 >> 32), 0x5410);
        a[3] = __byte_perm((uint32_t)w1, (uint32_t)(w1 >> 32), 0x7632);
        /* Thread 0 of a quad gives the scale of its row, thread 1 that of the row 8 below. */
        const uint32_t sa = ((const uint8_t*)scr)[(g & 7u) * 16u + (lane >> 2) + 8u * (lane & 1u)];
        if (nb_live == NB) { /* a full block, which is nearly every one: no test between the MMAs */
#pragma unroll
          for (uint32_t b = 0; b < NB; b++) {
            const uint4 r = xb[(b * X::GW + gl) * 32u];
            p8::mma_mxf8(tot[b], a, r.x, r.y, sa, r.z);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; b++) {
            if (b >= nb_live) break;
            const uint4 r = xb[(b * X::GW + gl) * 32u];
            p8::mma_mxf8(tot[b], a, r.x, r.y, sa, r.z);
          }
        }
      }
    }
    if (NBUF == 1u && w + 1u < nw) __syncthreads(); /* the next window takes the place of this one */
  }

  if (!live) return;
#pragma unroll
  for (uint32_t b = 0; b < NB; b++) {
    if (b >= nb_live) break;
    put<EPI>(p, tot[b], m0 + b * 8u, tile * 16u, lane);
  }
}

/* ---- launches --------------------------------------------------------------------------------------- */

template <uint32_t EPI, uint32_t NB, uint32_t KW, uint32_t NBUF, uint32_t DIAG = 0>
SpkStatus launch_gemm(SpkRt* rt, GemmP p) {
  using X = Cut<NB, KW, NBUF>;
  constexpr auto kernel = k_mxf8_gemm<EPI, NB, KW, NBUF, DIAG>;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)X::Smem));
    allowed = true;
  }
  const uint32_t blocks = (p.m + X::Rows - 1u) / X::Rows, fit = kSlabBytes / (2u * p.k) / X::Rows;
  p.slab = min(blocks, max(fit, 1u));
  const dim3 grid(p.slab, (p.n / 16u + kWarps - 1u) / kWarps, (blocks + p.slab - 1u) / p.slab);
  spk_launch(rt, kernel, grid, kThreads, X::Smem, p);
  return spk_launched(rt, "P1 mxf8 gemm");
}

template <uint32_t EPI>
SpkStatus launch_profile(SpkRt* rt, const GemmP& p, uint32_t profile) {
  switch (profile) {
    case SPK_P8_B18_W128_2: return launch_gemm<EPI, 18, 128, 2>(rt, p);
    case SPK_P8_B18_W256_1: return launch_gemm<EPI, 18, 256, 1>(rt, p);
    case SPK_P8_B24_W128_2: return launch_gemm<EPI, 24, 128, 2>(rt, p);
    case SPK_P8_B12_W128_2: return launch_gemm<EPI, 12, 128, 2>(rt, p);
    case SPK_P8_DIAG_WEIGHTS: return launch_gemm<EPI, 18, 128, 2, 1>(rt, p);
    case SPK_P8_DIAG_WINDOWS: return launch_gemm<EPI, 18, 128, 2, 2>(rt, p);
    case SPK_P8_DIAG_BOTH: return launch_gemm<EPI, 18, 128, 2, 3>(rt, p);
  }
  return spk_fail(rt, SPK_E_UNSUPPORTED, "P1 mxf8: profile %u", profile);
}

}  // namespace

extern "C" SpkStatus spk_p1_mxf8_quant(SpkRt* rt, const void* x, uint32_t rows, uint32_t k, void* q) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, x && q && rows > 0 && k > 0 && k % 64u == 0, "P1 mxf8 quant: null buffers, or K = %u is not a multiple of 64", k);
  SPK_REQUIRE(rt, (((uintptr_t)x | (uintptr_t)q) & 15u) == 0, "P1 mxf8 quant: x and q must be aligned to 16 bytes");
  QuantP p;
  p.x = (const uint32_t*)x, p.q = (uint32_t*)q, p.units = (uint64_t)rows * (k / 64u);
  const uint64_t need = (p.units + kQuantWarps - 1u) / kQuantWarps, cap = (uint64_t)rt->sm_count * kQuantBlocks;
  spk_launch(rt, k_mxf8_quant, (uint32_t)(need < cap ? need : cap), kQuantWarps * 32u, 0, p);
  return spk_launched(rt, "P1 mxf8 quant");
}

extern "C" SpkStatus spk_p1_mxf8_linear(SpkRt* rt, const SpkLinearArgs* a, const void* q, uint32_t profile) {
  SPK_ARGS(rt, a, "P1 mxf8");
  const SpkWeight& w = a->w;
  SPK_REQUIRE(rt, w.dev && q && a->y && a->rows > 0, "P1 mxf8: null weight, operands or output");
  SPK_REQUIRE(rt, w.format == SPK_FMT_MXFP8_T16 && w.n > 0 && w.n % 16u == 0 && w.k > 0 && w.k % 64u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 528u,
              "P1 mxf8: not an MXFP8_T16 matrix [%u, %u] with K a multiple of 64", w.n, w.k);
  SPK_REQUIRE(rt, a->epilogue == SPK_EPI_NONE || a->epilogue == SPK_EPI_F32, "P1 mxf8: epilogue %u", a->epilogue);
  /* Codes by 8 bytes, records by 16, four outputs of BF16 or two of FP32 by 8. */
  SPK_REQUIRE(rt, (((uintptr_t)w.dev | w.stride_bytes | (uintptr_t)a->y) & 7u) == 0 && ((uintptr_t)q & 15u) == 0 && w.n % 4u == 0, "P1 mxf8: misaligned tiles, operands or output");
  GemmP p;
  p.w = (const uint8_t*)w.dev, p.stride = w.stride_bytes, p.q = (const uint8_t*)q, p.y = a->y;
  p.n = w.n, p.k = w.k, p.m = a->rows, p.slab = 1;
  return a->epilogue == SPK_EPI_F32 ? launch_profile<SPK_EPI_F32>(rt, p, profile) : launch_profile<SPK_EPI_NONE>(rt, p, profile);
}

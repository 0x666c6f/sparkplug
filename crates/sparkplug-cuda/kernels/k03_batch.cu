/* k03_batch.cu — K03 over the rows of a step program for several slots: 5 … 32 of them, 1 + K per
 * slot (ADR-003), and one slot's window over a matrix too wide for the kernel of a window. The
 * weights are streamed once for all rows.
 *
 * Every row comes out bit for bit as it does alone (k03_linear.cu), which is what makes a slot's
 * tokens independent of the company it decodes in. So a row's arithmetic is that file's: the same
 * column ranges of a tile (`u4_ksplit`, `decode_ksplit`: functions of the matrix), the same order
 * within a range, and the ranges' sums added in the same order. tests/batch.rs holds all of it to
 * bitwise equality.
 *
 * What a block of one row's or a window's kernel does — stage all K activations of every row, own
 * whole tiles — does not carry over: the staging of 24 rows is three times a block's shared memory.
 * Here a block owns column ranges as well as tiles. The grid is (tile groups, column parts); a block
 * stages the activations of its own columns, one window at a time when a range is longer than what
 * fits, and a warp owns a unit of work, one tile × one column range. The sums of the units go to a
 * scratch buffer, f32 [range][row][n] (rt->linear_parts, one per lane), and a second, short grid
 * (`k_linear_parts`) adds the ranges and applies the epilogue.
 *
 *   k_linear_u4_batch     INT4 whose single row takes the 4-bit integer path
 *   k_linear_fp16_batch   MXFP8, and the INT4 matrices of too many columns for that path
 */
#include "k03_linear.cuh"

namespace {

constexpr uint32_t kBatchRows = SPK_STEP_ROWS;
static_assert(kBatchRows <= 32, "16 pairs in U4 and four batches in FP16");
constexpr uint32_t kWindowRows = 4;        /* the most a kernel of k03_linear.cu serves in one launch */
constexpr uint32_t kBatchBlocks = 48;      /* one block per SM: the staging takes most of its shared memory */
/* The stream's first matrix behind a fork, a mixer's in-projection or q ‖ k ‖ v, starts together with the
 * router, which feeds the experts on the side. With a block on every SM the router's four short kernels waited
 * for blocks of the matrix to end, and at 16 rows the experts started 283 µs into a GDP block. They start after
 * 132 with 36 blocks here, no kernel placed early on the SMs this leaves (`k_linear_parts`, K09) and no memset
 * in the router's chain (k05_router.cu). */
constexpr uint32_t kFirstBlocks = 36;
constexpr uint32_t kBatchKs = 12;          /* the largest column split */

struct BatchP {
  LinP l;                 /* m = rows, ksplit = column ranges, rounds */
  float* parts;           /* f32 [ksplit][m][n] */
  uint32_t rb;            /* column ranges of a block */
  uint32_t tb;            /* tiles of a round of a block; tb · rb warps */
  uint32_t win;           /* 32-column groups staged at a time; less than a block's only when rb = 1 */
};

/* ---- INT4: the integer path --------------------------------------------------------------------- */

/* D(16×8, s32) = A(16×32, s8) · B(32×8, s8) + C, C the same for both rows of a pair of columns; the
 * fragment maps of `mma_m16n8k32_u8s8` (k03_linear.cu). */
__device__ __forceinline__ void mma_m16n8k32_s8s8(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, int c_lo, int c_hi) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%11,%11};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c_lo), "r"(c_hi));
}

/* 2^e for e ≤ 104, subnormal below −126 and 0 below −149. */
__device__ __forceinline__ float pow2_or_zero(int e) {
  return e >= -126 ? __uint_as_float((uint32_t)(e + 127) << 23) : e >= -149 ? __uint_as_float(1u << (e + 149)) : 0.0f;
}

constexpr float kIntBias = 12582912.0f;     /* 1.5 · 2^23: a float whose low mantissa bits are an integer */
constexpr uint32_t kIntBiasBits = 0x4B400000u;
constexpr uint32_t kStageAhead = 4;         /* activation loads a thread has in flight */
/* Groups a warp asks L2 for before the wait, while the grids before this one still compute, and the groups
 * between a request and the load that takes the line from then on: as few as keep the memory busy, because
 * what a warp has asked for early it still has to compute when there is nothing left to ask for. */
constexpr uint32_t kFirst = 16, kAhead = 4;

/* `k_linear_u4` (one row) over up to 2 · NS rows. That kernel's term of a group and digit pair is
 *
 *     sum = fma(scale · 2^ea, float(il) · 2^eb', sum),   il = Σ (code − zp) · pair_t(x)
 *
 * with exact integers il and the activation group's exponent in two factors. Here it is
 * fma(scale, float(il) · F, sum) with F = 2^(ea + eb'): the same exact product, hence the same
 * rounding, for every group whose largest activation is zero or within 2^-120 … 2^109. (Above that
 * a row's outputs are NaN here, as they are for a non-finite activation; below, the group counts as
 * zero.) The integers come from the 8-bit tensor core:
 *
 *   A   code − zp as a signed byte, the lane's two tile rows of both k-steps of a group.
 *   B   an activation's four digit pairs plus 8, signed bytes (see `k_linear_u4_rows`), two rows
 *       per MMA.
 *   C   −8 · Σ (code − zp), from an MMA with ones, which takes the 8 out again, plus the bits of
 *       1.5 · 2^23: the result is then a float, 1.5 · 2^23 + il, and one fused operation both
 *       removes the bias and multiplies by F.
 *
 * So a row costs a lane, per group, half a tensor-core operation and five fused ones.
 *
 * Shared memory: bst[win][NS][32] 8-byte pairs (the B words of a group's two k-steps) |
 * fac[win][NS][4][2] F per digit pair and row | scr[W][64] words (a line of scales, a line of zero
 * points per warp). */
template <int NS, int W>
__global__ void __launch_bounds__(W * 32, 1) k_linear_u4_batch(BatchP bp) {
  extern __shared__ unsigned long long smem8[];
  const LinP& p = bp.l;
  const uint32_t G = p.k / 32u, KS = p.ksplit, R = p.m, nthreads = blockDim.x;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, gid = lane >> 2, t = lane & 3u;
  uint32_t* bst = (uint32_t*)smem8;
  float* fac = (float*)(bst + bp.win * (uint32_t)NS * 64u);
  uint32_t* scr = (uint32_t*)(fac + bp.win * (uint32_t)NS * 8u) + warp * 64u;

  const uint32_t tiles = p.n / 16u, kr = blockIdx.y * bp.rb + warp % bp.rb;   /* the warp's column range */
  const uint32_t g0 = (kr * G) / KS, g1 = ((kr + 1u) * G) / KS, span = g1 - g0;
  const uint32_t b0 = (blockIdx.y * bp.rb * G) / KS, b1 = (min((blockIdx.y + 1u) * bp.rb, KS) * G) / KS;   /* the block's groups */
  const uint32_t nw = (b1 - b0 + bp.win - 1u) / bp.win;
  const uint32_t per_round = gridDim.x * bp.tb;
  uint32_t tile = blockIdx.x * bp.tb + warp / bp.rb;

  /* Groups [f, f + kChunk) of the warp's walk — its range of one tile after the other — into L2. */
  constexpr uint32_t kChunk = NS == 8 ? 8u : 4u, kCodeLines = 2u * kChunk, kLines = kCodeLines + kChunk / 4u + 1u; /* codes, scales, one of zero points */
  auto ahead = [&](uint32_t f) {
    const uint32_t i = lane < kCodeLines ? lane >> 1 : (lane - kCodeLines) * 4u;
    const uint32_t fi = f + i, u = fi / span, g = g0 + (fi - u * span), at = tile + u * per_round;
    if (kr < KS && at < tiles && lane < kLines) {
      const uint32_t line = lane < kCodeLines ? 2u * g + (lane & 1u) : G * 2u + (g >> 2);
      const uint8_t* tp = p.w + (uint64_t)at * p.stride;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(lane + 1u < kLines ? tp + (uint64_t)line * 128u : tp + (uint64_t)G * 288u + ((g0 + (f - f / span * span)) >> 4) * 128u));
    }
  };
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K03>();
  uint32_t n0 = 0, n1 = 0, nsc = 0, nzp = 0;
  auto request = [&](uint32_t at, uint32_t g, bool first) {
    const uint32_t* tw = (const uint32_t*)(p.w + (uint64_t)at * p.stride) + lane;
    n0 = K03_LDW(tw + (2u * g) * 32u);
    n1 = K03_LDW(tw + (2u * g + 1u) * 32u);
    if (first || (g & 3u) == 0u) nsc = K03_LDW(tw + G * 64u + (g >> 2) * 32u);
    if (first || (g & 15u) == 0u) nzp = K03_LDW(tw + G * 72u + (g >> 4) * 32u);
  };
  /* Weights are no kernel's output: the first lines are requested before the wait for the grid
   * that wrote the activations, and arrive while the block stages them. */
  if (kr < KS && tile < tiles) request(tile, g0, true);
#pragma unroll
  for (uint32_t f = 0; f < kFirst; f += kChunk) ahead(f);
  spk_pdl_entry();

  /* Groups [w0, w0 + wc) of every row, as `k_linear_u4` stages them. Item i is (row m, group, u):
   * the eight threads of a group are neighbours in a warp, u = 4 · (k-step) + tt owning columns
   * 2tt, 2tt + 1, 8 + 2tt, 9 + 2tt of the k-step. */
  auto stage = [&](uint32_t w0, uint32_t wc) {
    const uint32_t items = R * wc * 8u;
    for (uint32_t base = warp * 32u; base < items; base += kStageAhead * nthreads) {
      uint32_t p0[kStageAhead], p1[kStageAhead];
#pragma unroll
      for (uint32_t a = 0; a < kStageAhead; a++) {
        const uint32_t i = base + lane + a * nthreads, m = i / (wc * 8u), ii = i - m * (wc * 8u);
        p0[a] = p1[a] = 0u;
        if (i < items) {
          const uint32_t* xw = (const uint32_t*)(p.x + (uint64_t)m * p.k + (2u * w0 + (ii >> 2)) * 16u) + (ii & 3u);
          p0[a] = xw[0];
          p1[a] = xw[4];
        }
      }
#pragma unroll
      for (uint32_t a = 0; a < kStageAhead; a++) {
        const uint32_t i = base + lane + a * nthreads, m = i / (wc * 8u), ii = i - m * (wc * 8u);
        if (base + a * nthreads >= items) break;
        uint32_t mx = max(max(p0[a] & 0x7FFFu, (p0[a] >> 16) & 0x7FFFu), max(p1[a] & 0x7FFFu, (p1[a] >> 16) & 0x7FFFu));
        for (int o = 1; o < 8; o <<= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        if (i >= items) continue;
        const uint32_t emax = max(mx >> 7, 1u), gi = ii >> 3, s = (ii >> 2) & 1u, tt = ii & 3u;
        const uint32_t v0 = fixed_digits(p0[a] & 0xFFFFu, emax) ^ 0x08080808u, v1 = fixed_digits(p0[a] >> 16, emax) ^ 0x08080808u;
        const uint32_t v2 = fixed_digits(p1[a] & 0xFFFFu, emax) ^ 0x08080808u, v3 = fixed_digits(p1[a] >> 16, emax) ^ 0x08080808u;
        uint32_t* bs = bst + ((gi * (uint32_t)NS + (m >> 1)) * 32u + 4u * (m & 1u) + tt) * 2u + s;
        /* The four words are the 4 × 4 byte transpose of v0 … v3. */
        const uint32_t l01 = __byte_perm(v0, v1, 0x5140u), h01 = __byte_perm(v0, v1, 0x7362u);
        const uint32_t l23 = __byte_perm(v2, v3, 0x5140u), h23 = __byte_perm(v2, v3, 0x7362u);
        bs[0] = __byte_perm(l01, l23, 0x5410u);
        bs[16] = __byte_perm(l01, l23, 0x7632u);
        bs[32] = __byte_perm(h01, h23, 0x5410u);
        bs[48] = __byte_perm(h01, h23, 0x7632u);
        if (s == 0u) {
          const float f = emax > 236u ? __uint_as_float(0x7FC00000u) : pow2_or_zero((int)emax - 156 + 8 * (int)tt);
          fac[((gi * (uint32_t)NS + (m >> 1)) * 4u + tt) * 2u + (m & 1u)] = f;
        }
      }
    }
  };

  const uint32_t zsh = 4u * gid;
  const uint16_t* scl = (const uint16_t*)scr + gid;
  float* out = bp.parts + ((uint64_t)kr * R) * p.n;
  for (uint32_t r = 0; r < p.rounds; r++) {
    const bool live = kr < KS && tile < tiles;
    float tl[2 * NS], th[2 * NS];
#pragma unroll
    for (int m = 0; m < 2 * NS; m++) tl[m] = th[m] = 0.0f;
    for (uint32_t w = 0; w < nw; w++) {
      const uint32_t w0 = b0 + w * bp.win, w1 = min(w0 + bp.win, b1);
      if (r == 0u || nw > 1u) {
        /* A window replaces the one every warp has finished with. */
        if (r + w > 0u) __syncthreads();
        stage(w0, w1 - w0);
        __syncthreads();
      }
      if (!live) continue;
      for (uint32_t g = max(g0, w0); g < min(g1, w1); g++) {
        if (g == g0 || (g & 3u) == 0u) {
          __syncwarp();
          scr[lane] = nsc;
        }
        if (g == g0 || (g & 15u) == 0u) scr[32u + lane] = nzp;
        __syncwarp();
        const uint32_t c0 = n0, c1 = n1;
        if (g + 1u < g1) {
          request(tile, g + 1u, false);
        } else if (r + 1u < p.rounds && tile + per_round < tiles) {
          request(tile + per_round, g0, true);
        }
        if ((g - g0) % kChunk == 0u && r * span + (g - g0) + kAhead + kChunk > kFirst) ahead(g - g0 + kAhead);
        const uint32_t* zw = scr + 32u + (g & 15u) * 2u;
        const uint32_t zl = (zw[0] >> zsh) & 15u, zh = (zw[1] >> zsh) & 15u;
        const float sl = bf16_to_f32(scl[(g & 3u) * 16u]), sh = bf16_to_f32(scl[(g & 3u) * 16u + 8u]);
        /* code − zp per byte: codes + (128 − zp) carries into no neighbour, and the top bit flips. */
        const uint32_t ol = (128u - zl) * 0x01010101u, oh = (128u - zh) * 0x01010101u;
        const uint32_t a[4] = {(u4_codes_lo(c0) + ol) ^ 0x80808080u, (u4_codes_hi(c0) + oh) ^ 0x80808080u, (u4_codes_lo(c1) + ol) ^ 0x80808080u,
                               (u4_codes_hi(c1) + oh) ^ 0x80808080u};
        int ones[4];
        mma_m16n8k32_s8s8(ones, a, 0x01010101u, 0x01010101u, 0, 0);
        const int kl = (int)kIntBiasBits - 8 * ones[0], kh = (int)kIntBiasBits - 8 * ones[2];
        const uint32_t gi = g - w0;
#pragma unroll
        for (uint32_t q = 0; q < (uint32_t)NS; q++) {
          if (2u * q >= R) break;
          const uint2 b = *(const uint2*)(bst + ((gi * (uint32_t)NS + q) * 32u + lane) * 2u);
          const float2 f = *(const float2*)(fac + ((gi * (uint32_t)NS + q) * 4u + t) * 2u);
          int d[4];
          mma_m16n8k32_s8s8(d, a, b.x, b.y, kl, kh);
          const float bx = -kIntBias * f.x, by = -kIntBias * f.y;
          tl[2u * q] = fmaf(sl, fmaf(__int_as_float(d[0]), f.x, bx), tl[2u * q]);
          tl[2u * q + 1u] = fmaf(sl, fmaf(__int_as_float(d[1]), f.y, by), tl[2u * q + 1u]);
          th[2u * q] = fmaf(sh, fmaf(__int_as_float(d[2]), f.x, bx), th[2u * q]);
          th[2u * q + 1u] = fmaf(sh, fmaf(__int_as_float(d[3]), f.y, by), th[2u * q + 1u]);
        }
      }
    }
    if (live) {
      /* The digit pairs of a row meet: (pair 0 + pair 1) + (pair 2 + pair 3), in lanes 4 · gid + t.
       * Lane t ends up with rows ≡ t (mod 4): each exchange hands the partner the half it keeps. */
      float ul[NS + (NS & 1)], uh[NS + (NS & 1)];
      ul[NS + (NS & 1) - 1] = uh[NS + (NS & 1) - 1] = 0.0f;
#pragma unroll
      for (int q = 0; q < NS; q++) {
        const bool odd = (t & 1u) != 0u;
        ul[q] = (odd ? tl[2 * q + 1] : tl[2 * q]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? tl[2 * q] : tl[2 * q + 1], 1);
        uh[q] = (odd ? th[2 * q + 1] : th[2 * q]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? th[2 * q] : th[2 * q + 1], 1);
      }
#pragma unroll
      for (uint32_t h = 0; h < ((uint32_t)NS + 1u) / 2u; h++) {
        const bool up = (t & 2u) != 0u;
        const float vl = (up ? ul[2u * h + 1u] : ul[2u * h]) + __shfl_xor_sync(0xFFFFFFFFu, up ? ul[2u * h] : ul[2u * h + 1u], 2);
        const float vh = (up ? uh[2u * h + 1u] : uh[2u * h]) + __shfl_xor_sync(0xFFFFFFFFu, up ? uh[2u * h] : uh[2u * h + 1u], 2);
        const uint32_t m = 4u * h + t;
        if (m < R) {
          float* o = out + (uint64_t)m * p.n + tile * 16u + gid;
          o[0] = vl;
          o[8] = vh;
        }
      }
    }
    tile += per_round;
  }
}

/* ---- MXFP8 and wide INT4: the FP16 path ----------------------------------------------------------- */

/* `k_linear_decode` over NB batches of 8 rows: a unit's groups through the same operand tables and
 * the same two chained `mma.m16n8k16` per group and batch, `sum += scale · (group − zp · Σx)`.
 *
 * Shared memory, in 4-byte words: lut[256] | sx[win][NB·8] (INT4) | xs[win][2][NB][32][2]: the FP16
 * pairs of a k-step in the order of the B fragments, two per lane. */
template <int FMT, int NB, int W>
__global__ void __launch_bounds__(W * 32, 1) k_linear_fp16_batch(BatchP bp) {
  extern __shared__ unsigned long long smem8[];
  const LinP& p = bp.l;
  constexpr uint32_t CB = FMT == W_INT4 ? 256u : 512u, SB = FMT == W_INT4 ? 32u : 16u; /* code and scale bytes of a group */
  const uint32_t G = p.k / 32u, KS = p.ksplit, R = p.m, nthreads = blockDim.x;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, tq = lane & 3u, r_lo = lane >> 2;
  uint32_t* lut = (uint32_t*)smem8;
  float* sx = (float*)(lut + 256);
  uint32_t* xs = lut + 256u + (FMT == W_INT4 ? bp.win * (uint32_t)NB * 8u : 0u);

  const uint32_t tiles = p.n / 16u, kr = blockIdx.y * bp.rb + warp % bp.rb;
  const uint32_t g0 = kr * G / KS, g1 = (kr + 1u) * G / KS;
  const uint32_t b0 = blockIdx.y * bp.rb * G / KS, b1 = min((blockIdx.y + 1u) * bp.rb, KS) * G / KS;
  const uint32_t nw = (b1 - b0 + bp.win - 1u) / bp.win;
  const uint32_t per_round = gridDim.x * bp.tb;
  uint32_t tile = blockIdx.x * bp.tb + warp / bp.rb;

  auto ahead = [&](uint32_t at) {
    if (kr < KS && at < tiles) {
      const uint8_t* tp = p.w + (uint64_t)at * p.stride;
      spk_prefetch_l2(tp + (uint64_t)g0 * CB, (uint64_t)(g1 - g0) * CB, lane, 32u);
      spk_prefetch_l2(tp + (uint64_t)G * CB + (uint64_t)g0 * SB, (uint64_t)(g1 - g0) * SB, lane, 32u);
      if (FMT == W_INT4) spk_prefetch_l2(tp + (uint64_t)G * 288u + (uint64_t)g0 * 8u, (uint64_t)(g1 - g0) * 8u, lane, 32u);
    }
  };
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K03>();
  build_lut<FMT>(lut, tid, nthreads);
  ahead(tile);
  spk_pdl_entry();

  /* Groups [w0, w0 + wc) of every row: the BF16 pairs go straight to their places, all in flight at
   * once, and are converted there. */
  auto stage = [&](uint32_t w0, uint32_t wc) {
    const uint32_t items = R * wc * 16u; /* pairs of columns */
    auto place = [&](uint32_t i, uint32_t& m, uint32_t& c) -> uint32_t* {
      m = i / (wc * 16u);
      c = i - m * (wc * 16u);
      return xs + (((c >> 3) * (uint32_t)NB + (m >> 3)) * 32u + (m & 7u) * 4u + (c & 3u)) * 2u + ((c >> 2) & 1u);
    };
    uint32_t m, c;
    for (uint32_t i = tid; i < items; i += nthreads) {
      uint32_t* dst = place(i, m, c);
      cp_async4(dst, (const uint32_t*)(p.x + (uint64_t)m * p.k + w0 * 32u) + c);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    for (uint32_t i = tid; i < items; i += nthreads) {
      uint32_t* dst = place(i, m, c);
      *dst = bf16x2_to_f16x2(*dst);
    }
    /* The rows a batch does not have. */
    for (uint32_t i = items + tid; i < (uint32_t)NB * 8u * wc * 16u; i += nthreads) *place(i, m, c) = 0u;
    if (FMT == W_INT4) {
      __syncthreads();
      /* Σ x per (group, row), from the FP16 values the tensor core sees, in column order. */
      for (uint32_t i = tid; i < wc * (uint32_t)NB * 8u; i += nthreads) {
        const uint32_t g = i / ((uint32_t)NB * 8u), row = i - g * ((uint32_t)NB * 8u);
        float s = 0.0f;
        for (uint32_t q = 0; q < 16u; q++) {
          const uint32_t v = *place(row * (wc * 16u) + g * 16u + q, m, c);
          s += f16_to_f32((uint16_t)(v & 0xFFFFu));
          s += f16_to_f32((uint16_t)(v >> 16));
        }
        sx[i] = s;
      }
    }
  };

  float* out = bp.parts + ((uint64_t)kr * R) * p.n;
  for (uint32_t r = 0; r < p.rounds; r++) {
    const bool live = kr < KS && tile < tiles;
    const uint8_t* tp = p.w + (uint64_t)tile * p.stride;
    float tot[NB][4];
#pragma unroll
    for (int b = 0; b < NB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;
    if (r + 1u < p.rounds) ahead(tile + per_round);
    for (uint32_t w = 0; w < nw; w++) {
      const uint32_t w0 = b0 + w * bp.win, w1 = min(w0 + bp.win, b1);
      if (r == 0u || nw > 1u) {
        if (r + w > 0u) __syncthreads();
        stage(w0, w1 - w0);
        __syncthreads();
      }
      if (!live) continue;
      const uint32_t ga = max(g0, w0), gz = min(g1, w1);
      /* Two groups' weight and scale loads are in flight before the first of their MMAs. */
      for (uint32_t gb = ga; gb < gz; gb += 2u) {
        uint32_t rq[2][2][4];
        GroupScale<FMT> gq[2];
#pragma unroll
        for (uint32_t j = 0; j < 2u; j++) {
          if (gb + j < gz) {
            load_a_raw<FMT>(rq[j][0], tp, 2u * (gb + j), lane, p.k, l2_policy);
            load_a_raw<FMT>(rq[j][1], tp, 2u * (gb + j) + 1u, lane, p.k, l2_policy);
            gq[j].load(tp, G, gb + j, r_lo);
          }
        }
#pragma unroll
        for (uint32_t j = 0; j < 2u; j++) {
          if (gb + j >= gz) break;
          const uint32_t gi = gb + j - w0;
          float c[NB][4];
#pragma unroll
          for (int b = 0; b < NB; b++) c[b][0] = c[b][1] = c[b][2] = c[b][3] = 0.0f;
#pragma unroll
          for (uint32_t s = 0; s < 2u; s++) {
            uint32_t a[4];
            raw_to_a<FMT>(a, rq[j][s], lut);
#pragma unroll
            for (int b = 0; b < NB; b++) {
              const uint2 v = *(const uint2*)(xs + (((gi * 2u + s) * (uint32_t)NB + (uint32_t)b) * 32u + lane) * 2u);
              const uint32_t bf[2] = {v.x, v.y};
              mma_m16n8k16(c[b], a, bf);
            }
          }
          const GroupScale<FMT>& gs = gq[j];
#pragma unroll
          for (int b = 0; b < NB; b++) {
            if (FMT == W_INT4) {
              const float s0 = sx[gi * (uint32_t)NB * 8u + (uint32_t)b * 8u + 2u * tq], s1 = sx[gi * (uint32_t)NB * 8u + (uint32_t)b * 8u + 2u * tq + 1u];
              /* The contraction ptxas gives `sum += s · (c − z · Σx)` in k_linear_decode. */
              tot[b][0] = fmaf(gs.s_lo, fmaf(-gs.z_lo, s0, c[b][0]), tot[b][0]);
              tot[b][1] = fmaf(gs.s_lo, fmaf(-gs.z_lo, s1, c[b][1]), tot[b][1]);
              tot[b][2] = fmaf(gs.s_hi, fmaf(-gs.z_hi, s0, c[b][2]), tot[b][2]);
              tot[b][3] = fmaf(gs.s_hi, fmaf(-gs.z_hi, s1, c[b][3]), tot[b][3]);
            } else {
              tot[b][0] = fmaf(gs.s_lo, c[b][0], tot[b][0]);
              tot[b][1] = fmaf(gs.s_lo, c[b][1], tot[b][1]);
              tot[b][2] = fmaf(gs.s_hi, c[b][2], tot[b][2]);
              tot[b][3] = fmaf(gs.s_hi, c[b][3], tot[b][3]);
            }
          }
        }
      }
    }
    if (live) {
#pragma unroll
      for (uint32_t b = 0; b < (uint32_t)NB; b++) {
        const uint32_t m = 8u * b + 2u * tq;
        float* o = out + (uint64_t)m * p.n + tile * 16u + r_lo;
        if (m < R) {
          o[0] = tot[b][0];
          o[8] = tot[b][2];
        }
        if (m + 1u < R) {
          o[p.n] = tot[b][1];
          o[(uint64_t)p.n + 8u] = tot[b][3];
        }
      }
    }
    tile += per_round;
  }
}

/* ---- the sum over the column ranges ---------------------------------------------------------------- */

/* A block: 64 output columns of every row. The ranges of a value are added from 0 in their order, as
 * the kernels of k03_linear.cu do in shared memory; then the epilogue. */
__global__ void __launch_bounds__(512) k_linear_parts(BatchP bp) {
  spk_pdl_entry();
  __shared__ float red[kBatchRows * 64u];
  const LinP& p = bp.l;
  const uint32_t tid = threadIdx.x, n0 = blockIdx.x * 64u, R = p.m, KS = p.ksplit;
  const bool rotate = p.epilogue == SPK_EPI_WHT64_HALF;
  for (uint32_t idx = tid; idx < R * 64u; idx += 512u) {
    const uint32_t m = idx >> 6, n = n0 + (idx & 63u);
    if (n >= p.n) continue;
    const float* src = bp.parts + (uint64_t)m * p.n + n;
    float q[kBatchKs];
#pragma unroll
    for (uint32_t k = 0; k < kBatchKs; k++) q[k] = k < KS ? src[(uint64_t)k * R * p.n] : 0.0f;
    float v = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kBatchKs; k++)
      if (k < KS) v += q[k];
    if (rotate) {
      red[idx] = v;
    } else {
      store_out(p, m, n, v);
    }
  }
  if (!rotate) return;
  __syncthreads();
  finish_block(p, red, R, 0u, n0, tid, 512u);
}

/* ---- launch plans ------------------------------------------------------------------------------------ */

/* The units of a matrix, tiles × column ranges, over at most `blocks` blocks: `rb` ranges and `tb`
 * tiles a block and round, in as few rounds of at most `warps` warps as there are, all equally full.
 * Which block computes a unit does not change what it computes. `cap`: groups a block can stage. */
dim3 plan_units(BatchP& bp, uint32_t blocks, uint32_t tiles, uint32_t groups, uint32_t warps, uint32_t cap) {
  const uint32_t ks = bp.l.ksplit, range = (groups + ks - 1u) / ks;
  uint32_t rb = min(ks, warps);
  while (rb > 1u && (rb * range > cap || ks % rb != 0u || warps % rb != 0u)) rb--;
  const uint32_t jb = (ks + rb - 1u) / rb, ib = max(blocks / jb, 1u), most = warps / rb;
  bp.rb = rb;
  bp.l.rounds = (tiles + ib * most - 1u) / (ib * most);
  bp.tb = (tiles + ib * bp.l.rounds - 1u) / (ib * bp.l.rounds);
  const uint32_t have = rb * range, nw = (have + cap - 1u) / cap;
  bp.win = (have + nw - 1u) / nw;
  return dim3((tiles + bp.l.rounds * bp.tb - 1u) / (bp.l.rounds * bp.tb), jb);
}

template <int NS, int W>
SpkStatus launch_u4_batch(SpkRt* rt, BatchP bp, uint32_t blocks) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_u4_batch<NS, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const uint32_t per_group = (uint32_t)NS * (64u + 8u) * 4u, scr = (uint32_t)W * 256u;
  const dim3 grid = plan_units(bp, blocks, bp.l.n / 16u, bp.l.k / 32u, (uint32_t)W, (kSmemLimit - scr) / per_group);
  const uint32_t warps = bp.rb * bp.tb;
  spk_launch(rt, k_linear_u4_batch<NS, W>, grid, warps * 32u, bp.win * per_group + warps * 256u, bp);
  return spk_launched(rt, "K03 linear_u4_batch");
}

template <int FMT, int NB>
SpkStatus launch_fp16_batch(SpkRt* rt, BatchP bp, uint32_t blocks) {
  constexpr int W = 16;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_linear_fp16_batch<FMT, NB, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const uint32_t per_group = (uint32_t)NB * (512u + (FMT == W_INT4 ? 32u : 0u));
  const dim3 grid = plan_units(bp, blocks, bp.l.n / 16u, bp.l.k / 32u, (uint32_t)W, (kSmemLimit - 1024u) / per_group);
  spk_launch(rt, k_linear_fp16_batch<FMT, NB, W>, grid, bp.rb * bp.tb * 32u, 1024u + bp.win * per_group, bp);
  return spk_launched(rt, "K03 linear_fp16_batch");
}

}  // namespace

bool spk_linear_batch_takes(const SpkLinearArgs* a) {
  const SpkWeight& w = a->w;
  if (a->row_sel == SPK_ROWS_COMMIT || a->rows < 2u || a->rows > kBatchRows || w.n % 16u || w.k % 32u) return false;
  if (w.format != SPK_FMT_INT4G32_T16 && w.format != SPK_FMT_MXFP8_T16) return false;
  const int fmt = w.format == SPK_FMT_INT4G32_T16 ? W_INT4 : W_MXFP8;
  const uint32_t tiles = w.n / 16u, groups = w.k / 32u;
  const bool u4 = fmt == W_INT4 && u4_applies(linear_params(a), 1u, false);
  const uint32_t ks = u4 ? u4_ksplit(tiles, groups) : decode_ksplit(fmt, a->ksplit, tiles, groups, w.k);
  if ((uint64_t)w.n * a->rows * ks * 4u > SPK_LINEAR_PARTS_BYTES) return false;
  /* A window is with `k_linear_u4_rows` as long as that kernel stages all of it. */
  if (a->rows <= kWindowRows) return u4 && u4_rows_smem(groups, a->rows, kU4RowsWarps) > kSmemLimit;
  /* The FP16 path serves as many rows as its block stages, up to 8, in one launch already. */
  return u4 || a->rows > 8u || decode_smem(fmt, ks, a->rows, w.k) > kSmemLimit;
}

SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs* a, bool first) {
  const uint32_t tiles = a->w.n / 16u, groups = a->w.k / 32u, rows = a->rows, blocks = first ? kFirstBlocks : kBatchBlocks;
  BatchP bp;
  bp.l = linear_params(a);
  bp.parts = (float*)rt->linear_parts[rt->lane ? 1 : 0];
  if (a->w.format == SPK_FMT_INT4G32_T16 && u4_applies(bp.l, 1u, false)) {
    bp.l.ksplit = u4_ksplit(tiles, groups);
    /* One block has an SM and its registers: 80 a thread with 24 warps, 128 with 16. Up to eight rows the
     * warps are worth more. With more rows the sums do not fit 80 registers beside what is in flight, and
     * the in-projection of a GDP block takes 185 to 190 µs with 16 warps, 199 to 205 with 24 (16 rows). */
    if (rows <= 4u) {
      SPK_TRY((launch_u4_batch<2, 24>(rt, bp, blocks)));
    } else if (rows <= 6u) {
      SPK_TRY((launch_u4_batch<3, 24>(rt, bp, blocks)));
    } else if (rows <= 8u) {
      SPK_TRY((launch_u4_batch<4, 24>(rt, bp, blocks)));
    } else if (rows <= 12u) {
      SPK_TRY((launch_u4_batch<6, 16>(rt, bp, blocks)));
    } else if (rows <= 16u) {
      SPK_TRY((launch_u4_batch<8, 16>(rt, bp, blocks)));
    } else if (rows <= 24u) {
      SPK_TRY((launch_u4_batch<12, 16>(rt, bp, blocks)));
    } else {
      /* 64 accumulators a thread. Eight warps leave room for staging and weights. */
      SPK_TRY((launch_u4_batch<16, 8>(rt, bp, blocks)));
    }
  } else {
    const bool int4 = a->w.format == SPK_FMT_INT4G32_T16;
    bp.l.ksplit = decode_ksplit(int4 ? W_INT4 : W_MXFP8, a->ksplit, tiles, groups, a->w.k);
    if (rows <= 8u) {
      SPK_TRY(int4 ? (launch_fp16_batch<W_INT4, 1>(rt, bp, blocks)) : (launch_fp16_batch<W_MXFP8, 1>(rt, bp, blocks)));
    } else if (rows <= 16u) {
      SPK_TRY(int4 ? (launch_fp16_batch<W_INT4, 2>(rt, bp, blocks)) : (launch_fp16_batch<W_MXFP8, 2>(rt, bp, blocks)));
    } else if (rows <= 24u) {
      SPK_TRY(int4 ? (launch_fp16_batch<W_INT4, 3>(rt, bp, blocks)) : (launch_fp16_batch<W_MXFP8, 3>(rt, bp, blocks)));
    } else {
      SPK_TRY(int4 ? (launch_fp16_batch<W_INT4, 4>(rt, bp, blocks)) : (launch_fp16_batch<W_MXFP8, 4>(rt, bp, blocks)));
    }
  }
  if (first) rt->room = 2;
  /* Beside the other lane not a dependent launch: placed early, its blocks hold SMs that the other lane can use,
   * and only wait there for the units. */
  const dim3 grid((a->w.n + 63u) / 64u);
  if (rt->forked) spk_launch_alone(rt, k_linear_parts, grid, 512, 0, bp);
  else spk_launch(rt, k_linear_parts, grid, 512, 0, bp);
  return spk_launched(rt, "K03 linear_parts");
}

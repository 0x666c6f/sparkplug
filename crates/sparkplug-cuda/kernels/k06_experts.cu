/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): decode and prefill of W25 and MXFP4 experts.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* K06 w25_decode / K07 w25_prefill / K08 mxfp4_moe — routed experts over a Groups record, then the
 * slot reduction fused with the latent RMSNorm (CUDA_KERNELS.md K06–K08; semantics:
 * sparkplug-core/src/reference/k06.rs).
 *
 * One kernel template runs both stages of an expert, `h = act(W1 · a)` and `y = (W2 · h) · w · 4`,
 * for both formats. A persistent grid of 128-thread blocks pulls work items
 * (expert group, chunk of 8·NB routes, 64 output rows — or one 16-row tile × 4 column ranges for
 * W2); an expert shared by several rows of the window is streamed once per chunk. Each warp runs
 * `mma.m16n8k16` with the expert's codes decoded in registers as the A fragment:
 *
 *   W25Q2   a lane's u32 holds its two rows' 2-bit codes for a 16-column block; shifted by the
 *           lane's column pair, `__byte_perm` over the 4-entry FP16 codebook yields the fragment.
 *           The FP16 scale of a (row, 64-column group) multiplies the group's FP32 partial sum.
 *   MXFP4   E2M1 nibble pairs through a 256-entry byte table; E8M0 scale per (row, 32 columns).
 *
 * B fragments are read straight from the FP16 activations (the latent projection for W1, the `h`
 * scratch for W2). W1's epilogue is `clamped_relu2 · 0.25`, then for W25 the 64-point rotation.
 *
 * Slots without a route (pruned) must read as zero in `y`: block 0 of the W1 launch stamps the
 * first value of every slot with a sentinel NaN, W2 overwrites the routed ones, and the reduction
 * zero-fills the slots that still carry it. The CUDA kernels therefore need both scratch buffers.
 *
 * W25 in prefill, whatever the rows, takes `k_expert_gemm`: the blocked GEMM of K04
 * (k03_linear.cu) over the routes of an expert — a block owns 24 tiles × 96 routes, stages a
 * 256-column window of the routes' activations as B fragments and of each tile's code words in
 * shared memory, and keeps the accumulators in registers. The template above reads two words of
 * different rows per lane and 16-column block and its B fragments from 8 rows of global memory per
 * MMA, which the memory system charges per request.
 *
 * A decode window (the sampled row and its drafts at c1) takes
 * `k_expert_line` instead, W25 and MXFP4 (the drafter's experts): there every lane of the
 * template above reads one word of a different row per MMA, and the memory system charges per
 * request (M1_NOTES.md §5.2). The line kernel reads each code line once, as one coalesced load,
 * and no code moves between lanes — see its comment for how the tensor core is used. It works
 * route by route, so a row of a window comes out bit for bit as it does alone: what makes K = 2
 * and K = 0 emit the same tokens (G-X1). Of an expert that rows of the window share W1 is streamed
 * once for up to three routes (kLineShare), W2 once per route. Its sums run in another order than the
 * template's, so an MXFP4 row is not the template's bit for bit.
 *
 * A step program of more rows (the windows of several slots) takes the kernels of k06_batch.cu for
 * W25, and k08_batch.cu's for W1 of MXFP4: they stream an expert once for up to eight routes and give
 * every route the bits of the line kernel. W2 of MXFP4, by row, stays with the line kernel at any number of rows.
 */
#include "k06_experts.cuh"
#include "sparkplug_s2.h"

namespace {

/* Rows of a prefill pass `k_expert_line` takes: none. Its sums run in another order than the GEMM's, and a row's
 * bits would depend on how many rows of other prompts are read with it. */
constexpr uint32_t kLineRows = 0;
constexpr uint32_t kStepRows = 32;        /* rows of a step program at most (SPK_STEP_ROWS), all of which it or k06_batch.cu takes */
constexpr uint32_t kDraftRows = kStepRows; /* the same for K08: the drafter's rows, one an entry, and the windows of a trunk with MXFP4 experts */
constexpr uint32_t kLineAhead = 1;        /* pairs of code lines a warp of `k_expert_line` has in flight (2: no gain) */
constexpr uint32_t kScaleLines = 4;       /* scale lines of a warp's rows, at most */
constexpr uint32_t kLineShare = 3;        /* routes of one expert a W1 item of a window takes */

__device__ __forceinline__ float e2m1_value(uint32_t c) {
  const uint32_t m = c & 7u;
  const float v = m < 4u ? 0.5f * (float)m : (m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f);
  return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float e8m0_value(uint32_t e) { return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? e << 23 : 0x00400000u); }

/* The FP16 pair of an MXFP4 byte (low nibble first), as `k_expert`'s table holds it: an E2M1
 * magnitude 0, 0.5, 1, 1.5, 2, 3, 4, 6 is the high byte 00 38 3C 3E 40 42 44 46 of its FP16 (the
 * low byte is zero), picked by __byte_perm, and the code's sign bit is the FP16's. */
__device__ __forceinline__ uint32_t fp4_pair(uint32_t b) {
  const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 7u) << 4) | ((b & 0x70u) << 8));
  return mag | ((b & 8u) << 12) | ((b & 0x80u) << 24);
}

/* The A fragment of a lane for 16-column block `col16` of tile rows r0 and r1 = r0 + 8. */
template <int FMT>
__device__ __forceinline__ void expert_a(uint32_t a[4], const uint8_t* codes, uint64_t r0, uint32_t k, uint32_t col16, uint32_t tq, const uint32_t* lut) {
  if (FMT == X_W25) {
    const uint64_t rb = k / 4u; /* bytes per row */
    const uint32_t lo = __ldg((const uint32_t*)(codes + r0 * rb) + col16) >> (2u * tq);
    const uint32_t hi = __ldg((const uint32_t*)(codes + (r0 + 8u) * rb) + col16) >> (2u * tq);
    a[0] = w25_pair(lo & 0x0303u);
    a[1] = w25_pair(hi & 0x0303u);
    a[2] = w25_pair((lo >> 16) & 0x0303u);
    a[3] = w25_pair((hi >> 16) & 0x0303u);
  } else {
    const uint64_t rb = k / 2u;
    const uint32_t* pl = (const uint32_t*)(codes + r0 * rb) + col16 * 2u;
    const uint32_t* ph = (const uint32_t*)(codes + (r0 + 8u) * rb) + col16 * 2u;
    const uint32_t sh = 8u * tq;
    a[0] = lut[(__ldg(pl) >> sh) & 255u];
    a[1] = lut[(__ldg(ph) >> sh) & 255u];
    a[2] = lut[(__ldg(pl + 1) >> sh) & 255u];
    a[3] = lut[(__ldg(ph + 1) >> sh) & 255u];
  }
}

template <int FMT>
__device__ __forceinline__ void expert_scale(float& s_lo, float& s_hi, const uint8_t* scales, uint64_t r0, uint32_t groups, uint32_t g) {
  if (FMT == X_W25) {
    const uint16_t* sc = (const uint16_t*)scales;
    s_lo = f16_to_f32(__ldg(sc + r0 * groups + g));
    s_hi = f16_to_f32(__ldg(sc + (r0 + 8u) * groups + g));
  } else {
    s_lo = e8m0_value(__ldg(scales + r0 * groups + g));
    s_hi = e8m0_value(__ldg(scales + (r0 + 8u) * groups + g));
  }
}

/* STAGE 1: W1, a block = 4 tiles (64 rows of h). STAGE 2: W2, a block = 1 tile × 4 column ranges.
 * NB: batches of 8 routes per pass. Shared, 4-byte words:
 * lut[256] | part[4·32·NB·4] | red[8·NB][16·TILES] | pre[2·(maxg + 1)]. */
template <int FMT, int STAGE, int NB>
__global__ void __launch_bounds__(128) k_expert(ExpP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr uint32_t TILES = STAGE == 1 ? 4u : 1u, KS = STAGE == 1 ? 1u : 4u, CAP = 8u * NB, OUT = 16u * TILES;
  constexpr uint32_t GROUP = FMT == X_W25 ? 64u : 32u;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  uint32_t* lut = smem;
  float* part = (float*)(smem + 256);
  float* red = part + 4u * 32u * NB * 4u;
  uint32_t* pre = (uint32_t*)(red + CAP * OUT);
  const int32_t* g_expert = p.g_expert;
  const int32_t* g_count = p.g_count;
  const int32_t* g_token = p.g_token;
  const int32_t* g_slot = p.g_slot;
  const float* g_weight = p.g_weight;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  const uint32_t subs = STAGE == 1 ? (p.n + 63u) / 64u : p.n / 16u;

  if (tid == 0) {
    /* Items and entries before each group; a group of c routes is ceil(c / CAP) chunks. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(g_count[gi], 0), p.slots - entries);
      items += (c + CAP - 1u) / CAP * subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
  }
  if (FMT == X_MXFP4) {
    for (uint32_t i = tid; i < 256u; i += 128u) {
      lut[i] = (uint32_t)f32_to_f16(e2m1_value(i & 15u)) | ((uint32_t)f32_to_f16(e2m1_value(i >> 4)) << 16);
    }
  }
  if (STAGE == 1 && blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint32_t tl = warp / KS, kp = warp % KS;
  const uint32_t tq = lane & 3u, r_lo = lane >> 2;
  const uint32_t G = p.k / GROUP;

  for (uint32_t item = blockIdx.x; item < total; item += gridDim.x) {
    uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
    while (hi - gi > 1u) {
      const uint32_t mid = (gi + hi) / 2u;
      if (pre[2u * mid] <= item) {
        gi = mid;
      } else {
        hi = mid;
      }
    }
    const uint32_t local = item - pre[2u * gi], chunk = local / subs, sub = local % subs;
    const uint32_t ent0 = pre[2u * gi + 1u] + chunk * CAP;
    const uint32_t cnt = min(CAP, pre[2u * gi + 3u] - ent0);
    const uint32_t e = (uint32_t)g_expert[gi];
    if (e >= p.n_experts) continue;
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
    const uint8_t* codes = rec + p.off_codes;
    const uint8_t* scales = rec + p.off_scales;
    const uint32_t tile = sub * TILES + tl;

    float tot[NB][4];
    for (int bt = 0; bt < NB; bt++)
      for (int j = 0; j < 4; j++) tot[bt][j] = 0.0f;
    if (tile < p.n / 16u) {
      /* The lane's B fragments: route bt·8 + lane/4 of the chunk, column pairs tq and tq + 4. */
      const uint32_t* xb[NB];
      bool on[NB];
      for (uint32_t bt = 0; bt < (uint32_t)NB; bt++) {
        const uint32_t m = bt * 8u + (lane >> 2);
        on[bt] = false;
        xb[bt] = (const uint32_t*)p.x;
        if (m < cnt) {
          const uint32_t t = (uint32_t)g_token[ent0 + m], s = (uint32_t)g_slot[ent0 + m];
          if (t < p.rows && s < p.top_k) {
            on[bt] = true;
            const uint64_t row = STAGE == 1 ? t : (uint64_t)t * p.top_k + s;
            xb[bt] = (const uint32_t*)(p.x + row * p.k) + tq;
          }
        }
      }
      const uint64_t r0 = (uint64_t)tile * 16u + r_lo;
      const uint32_t g0 = kp * G / KS, g1 = (kp + 1u) * G / KS;
      for (uint32_t g = g0; g < g1; g++) {
        float c[NB][4];
        for (int bt = 0; bt < NB; bt++)
          for (int j = 0; j < 4; j++) c[bt][j] = 0.0f;
        for (uint32_t cb = 0; cb < GROUP / 16u; cb++) {
          const uint32_t col16 = g * (GROUP / 16u) + cb;
          uint32_t a[4], b[2];
          expert_a<FMT>(a, codes, r0, p.k, col16, tq, lut);
          for (int bt = 0; bt < NB; bt++) {
            b[0] = 0u;
            b[1] = 0u;
            if (on[bt]) {
              b[0] = xb[bt][col16 * 8u];
              b[1] = xb[bt][col16 * 8u + 4u];
            }
            mma_m16n8k16(c[bt], a, b);
          }
        }
        float s_lo, s_hi;
        expert_scale<FMT>(s_lo, s_hi, scales, r0, G, g);
        for (int bt = 0; bt < NB; bt++) {
          tot[bt][0] += s_lo * c[bt][0];
          tot[bt][1] += s_lo * c[bt][1];
          tot[bt][2] += s_hi * c[bt][2];
          tot[bt][3] += s_hi * c[bt][3];
        }
      }
    }
    float* mine = part + (warp * 32u + lane) * (NB * 4u);
    for (int bt = 0; bt < NB; bt++)
      for (int j = 0; j < 4; j++) mine[bt * 4 + j] = tot[bt][j];
    __syncthreads();
    /* red[route][output row]: (row r of tile tl, route bt·8 + mm) is in lane 4(r%8) + mm/2,
     * slot 2(r/8) + mm%2 of batch bt, in each of the tile's KS warps. */
    for (uint32_t idx = tid; idx < cnt * OUT; idx += 128u) {
      const uint32_t m = idx / OUT, nl = idx % OUT, r = nl & 15u, bt = m >> 3, mm = m & 7u;
      const float* src = part + ((nl >> 4) * KS * 32u + 4u * (r & 7u) + (mm >> 1)) * (NB * 4u) + bt * 4u + 2u * (r >> 3) + (mm & 1u);
      float v = 0.0f;
      for (uint32_t q = 0; q < KS; q++) v += src[q * 32u * (NB * 4u)];
      red[idx] = STAGE == 1 ? clamped_relu2_f32(v, p.clamp) * 0.25f : v;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < cnt * OUT; idx += 128u) {
      const uint32_t m = idx / OUT, nl = idx % OUT;
      const uint32_t t = (uint32_t)g_token[ent0 + m], s = (uint32_t)g_slot[ent0 + m];
      const uint32_t row = sub * OUT + nl;
      if (t >= p.rows || s >= p.top_k || row >= p.n) continue;
      const uint64_t at = ((uint64_t)t * p.top_k + s) * p.n + row;
      if (STAGE == 1) {
        float v = red[idx];
        if (FMT == X_W25) {
          /* numerics::wht64_rotate: H(sign ⊙ v) / 8 over the block's 64 rows. */
          const float* blk = red + m * OUT;
          float acc = 0.0f;
          for (uint32_t i = 0; i < 64u; i++) {
            const uint32_t neg = (uint32_t)((p.wht_mask >> i) & 1ull) ^ (uint32_t)(__popc(i & nl) & 1);
            acc += neg ? -blk[i] : blk[i];
          }
          v = acc * 0.125f;
        }
        p.h[at] = f32_to_f16(v);
      } else {
        p.y[at] = red[idx] * g_weight[ent0 + m] * 4.0f;
      }
    }
    __syncthreads();
  }
}

/* ---- W25 prefill: the blocked GEMM over an expert's routes -------------------------------------- */

constexpr uint32_t kXgW = 24;                          /* warps per block; a multiple of 4 */
constexpr uint32_t kXgRoutes = 96;                     /* routes per item, times tiles per warp */

/* The blocking of a stage: TPW tiles per warp (kXgW·TPW tiles per item) over 96 / TPW routes, so
 * the accumulators of a lane stay 48 registers; windows of KW columns, NBUF of them in flight. */
template <uint32_t TPW, uint32_t KW, uint32_t NBUF>
struct Xg {
  static constexpr uint32_t NB = kXgRoutes / TPW / 8u;                 /* batches of 8 routes */
  static constexpr uint32_t Rows = NB * 8u, Cols = kXgW * TPW * 16u;   /* routes and output rows per item */
  static constexpr uint32_t Steps = KW / 16u, Gw = KW / 64u;           /* k-steps and scale groups per window */
  static constexpr uint32_t Cs = kXgW * TPW * 16u * Steps;             /* words: code words of a window */
  static constexpr uint32_t Ss = kXgW * TPW * 8u * Gw;                 /* words: FP16 scales of a window */
  static constexpr uint32_t Xs = Rows * KW / 2u;                       /* words: FP16 activations of a window */
  static constexpr uint32_t Buf = Cs + Ss + Xs;
  static constexpr uint32_t Rs = Cols + 4u;                            /* epilogue: words of a route, */
  static constexpr uint32_t Red = NBUF * Buf / Rs / 8u * 8u;           /* routes a round, */
  static constexpr uint32_t Chunks = Cols / 64u;                       /* and 64-value lines of a route */
  static_assert(KW % 128u == 0 && KW <= 256u && (NBUF == 1u || NBUF == 2u), "windows of k_expert_gemm");
  static_assert(Rows % kXgW == 0 && Red >= 8u, "the maps of k_expert_gemm");
};

__device__ __forceinline__ void mma_f16_new(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  const float zero = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(zero));
}
__device__ __forceinline__ void mma_f16_acc(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/* A stage of every routed expert over the window: h = rotate(act(W1 · a) / 4) (STAGE 1) or
 * y = (W2 · h) · w · 4 (STAGE 2).
 *
 * An item is (expert group, chunk of Rows routes, group of kXgW·TPW tiles); a persistent grid of
 * one block per SM pulls items, so an expert's weights are streamed once and its later items read
 * them from L2. W1 (4,096 rows) takes one tile per warp and 96 routes; W2 (768 rows) two tiles per
 * warp and 48 routes, so that an item covers every output row and a route's h (8 KB) is read once
 * — with two tile groups the second group's reads of h came from DRAM again. Per window of 256
 * columns the block stages
 *   xs   the routes' FP16 activations as B fragments, a 64-column line of a route per load, as
 *        `k_linear_gemm` does;
 *   cs   per tile, the 16 code words (one per 16-column block) of each of its 16 rows — a lane's A
 *        fragment for a k-step is two of these words, shifted by its column pair, through the FP16
 *        codebook (`w25_pair`);
 *   ss   per tile, the FP16 scales of its rows for the window's four 64-column groups.
 * A batch runs the four MMAs of a scale group chained through one temporary and scales the FP32
 * group sum into its accumulators, as the template above does.
 *
 * W2 reads each route's h once, from DRAM. While it computes over a window it asks for the next one
 * in L2, the routes' lines and the lines its code rows get to; W1's activations are few and stay.
 *
 * The epilogue reuses the staging area as red[route][output row], Red routes a round; four spare
 * words a route keep the four rows a warp stores at once in different banks. A warp then takes a
 * 64-value line of four routes at a time, a lane eight neighbours of one: STAGE 1 through
 * `clamped_relu2 · 0.25` and the rotation (numerics::wht64_rotate in its order: three butterfly
 * stages within a lane, three between lanes), STAGE 2 times the route weight.
 *
 * Shared memory, in 4-byte words: cs[Cs] | ss[Ss] | xs[Xs] (all three then red) | pre[2·(maxg + 1)]. */
template <int STAGE, uint32_t TPW, uint32_t KW, uint32_t NBUF>
__global__ void __launch_bounds__(kXgW * 32, 1) k_expert_gemm(ExpP p, ClampP clamp) {
  using X = Xg<TPW, KW, NBUF>;
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  float* red = (float*)smem;
  uint32_t* pre = smem + NBUF * X::Buf;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  const uint32_t tiles = p.n / 16u, subs = (tiles + kXgW * TPW - 1u) / (kXgW * TPW);
  const uint32_t G = p.k / 64u, rw = p.k / 16u; /* scale groups and code words per row */

  if (tid == 0) {
    /* Items and entries before each group; a group of c routes is ceil(c / Rows) chunks. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += (c + X::Rows - 1u) / X::Rows * subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
  }
  if (STAGE == 1) {
    for (uint32_t i = blockIdx.x * (kXgW * 32u) + tid; i < p.rows * p.top_k; i += gridDim.x * (kXgW * 32u)) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  /* The rotation's signs: of the lane's eight values, and of its own part in the stages between lanes. */
  float sgn[8], own[3];
#pragma unroll
  for (int i = 0; i < 8; i++) sgn[i] = STAGE == 1 && ((p.wht_mask >> (8u * (lane & 7u) + i)) & 1ull) ? -1.0f : 1.0f;
#pragma unroll
  for (int i = 0; i < 3; i++) own[i] = (lane >> i) & 1u ? -1.0f : 1.0f;

  for (uint32_t item = blockIdx.x; item < total; item += gridDim.x) {
    uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
    while (hi - gi > 1u) {
      const uint32_t mid = (gi + hi) / 2u;
      if (pre[2u * mid] <= item) {
        gi = mid;
      } else {
        hi = mid;
      }
    }
    const uint32_t local = item - pre[2u * gi], chunk = local / subs, sub = local % subs;
    const uint32_t ent0 = pre[2u * gi + 1u] + chunk * X::Rows;
    const uint32_t cnt = min(X::Rows, pre[2u * gi + 3u] - ent0), nb_live = (cnt + 7u) / 8u;
    const uint32_t e = (uint32_t)p.g_expert[gi];
    if (e >= p.n_experts) continue;
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;

    /* The routes this warp stages: r ≡ warp (mod W). */
    const uint32_t* xrow[X::Rows / kXgW];
    bool on[X::Rows / kXgW];
#pragma unroll
    for (int i = 0; i < (int)(X::Rows / kXgW); i++) {
      const uint32_t r = warp + i * kXgW;
      on[i] = false;
      xrow[i] = (const uint32_t*)p.x;
      if (r < cnt) {
        const uint32_t t = (uint32_t)p.g_token[ent0 + r], s = (uint32_t)p.g_slot[ent0 + r];
        if (t < p.rows && s < p.top_k) {
          on[i] = true;
          xrow[i] = (const uint32_t*)(p.x + (STAGE == 1 ? (uint64_t)t : (uint64_t)t * p.top_k + s) * p.k) + lane;
        }
      }
    }
    float tot[TPW][X::NB][4];
#pragma unroll
    for (int j = 0; j < (int)TPW; j++)
#pragma unroll
      for (int b = 0; b < (int)X::NB; b++) tot[j][b][0] = tot[j][b][1] = tot[j][b][2] = tot[j][b][3] = 0.0f;

    /* Window w into buffer w % NBUF, by cp.async: a lane copies word `lane` of each 64-column line
     * of its routes (to where the B fragment wants it), 16-byte pieces of its tiles' code rows and
     * pairs of their scales; what lies past K or a missing route is zero-filled. */
    auto issue = [&](uint32_t w) {
      uint32_t* buf = smem + (w % NBUF) * X::Buf;
      const uint32_t k0 = w * KW, kw = min(KW, p.k - k0);
#pragma unroll
      for (int i = 0; i < (int)(X::Rows / kXgW); i++) {
        const uint32_t r = warp + i * kXgW;
        uint32_t* dst = buf + X::Cs + X::Ss + ((r >> 3) * X::Steps * 32u + (lane >> 3) * 32u + (r & 7u) * 4u + (lane & 3u)) * 2u + ((lane >> 2) & 1u);
#pragma unroll
        for (int c = 0; c < (int)X::Gw; c++) cp_async4z(dst + c * 256, xrow[i] + k0 / 2u + c * 32, (on[i] && c * 64u < kw) ? 4u : 0u);
      }
#pragma unroll
      for (uint32_t j = 0; j < TPW; j++) {
        const uint32_t lt = j * kXgW + warp, tile = sub * (kXgW * TPW) + lt;
        if (tile >= tiles) continue;
        const uint32_t* codes = (const uint32_t*)(rec + p.off_codes) + (uint64_t)tile * 16u * rw;
        const uint16_t* scales = (const uint16_t*)(rec + p.off_scales) + (uint64_t)tile * 16u * G;
        uint32_t* cs = buf + lt * (16u * X::Steps);
        uint16_t* ss = (uint16_t*)(buf + X::Cs) + lt * (16u * X::Gw);
#pragma unroll
        for (uint32_t i = 0; i < X::Gw / 2u; i++) {
          const uint32_t q = lane + 32u * i, row = q / X::Gw, part = q % X::Gw;
          cp_async16z(cs + row * X::Steps + part * 4u, codes + (uint64_t)row * rw + k0 / 16u + part * 4u, part * 64u < kw ? 16u : 0u);
        }
        if (lane < 8u * X::Gw) {
          const uint32_t row = lane / (X::Gw / 2u), pair = lane % (X::Gw / 2u), g = k0 / 64u + 2u * pair;
          cp_async4z(ss + row * X::Gw + 2u * pair, scales + (uint64_t)row * G + g, g + 1u < G ? 4u : g < G ? 2u : 0u);
        }
      }
    };
    const uint32_t nw = (p.k + KW - 1u) / KW;
    /* STAGE 2: the lines of window w's routes, and those of its code rows that begin with it. */
    auto ahead = [&](uint32_t w) {
      const uint32_t k0 = w * KW;
#pragma unroll
      for (int i = 0; i < (int)(X::Rows / kXgW); i++) {
        if (on[i]) spk_prefetch_l2(xrow[i] - lane + k0 / 2u, min(KW, p.k - k0) * 2u, lane, 32u);
      }
      if (k0 % 512u) return;
#pragma unroll
      for (uint32_t j = 0; j < TPW; j++) {
        const uint32_t tile = sub * (kXgW * TPW) + j * kXgW + warp;
        if (tile < tiles && lane < 16u) spk_prefetch_l2(rec + p.off_codes + ((uint64_t)tile * 16u + lane) * (rw * 4u) + k0 / 4u, 128u, 0u, 1u);
      }
    };
    if (NBUF == 2u) {
      issue(0);
      cp_commit();
    }
    for (uint32_t w = 0; w < nw; w++) {
      if (NBUF == 1u) {
        issue(w);
        cp_commit();
      }
      /* Window w has landed, and (two buffers) every warp is past window w − 1, whose buffer
       * window w + 1 now takes. */
      cp_wait<0>();
      __syncthreads();
      if (STAGE == 2 && w + 1u < nw) ahead(w + 1u);
      if (NBUF == 2u) {
        if (w + 1u < nw) issue(w + 1u);
        cp_commit();
      }
      const uint32_t* buf = smem + (w % NBUF) * X::Buf;
      const unsigned long long* xs64 = (const unsigned long long*)(buf + X::Cs + X::Ss);
      const uint32_t kw = min(KW, p.k - w * KW);
#pragma unroll
      for (uint32_t j = 0; j < TPW; j++) {
        const uint32_t lt = j * kXgW + warp;
        if (sub * (kXgW * TPW) + lt >= tiles) continue;
        const uint32_t* cs = buf + lt * (16u * X::Steps);
        const uint16_t* ss = (const uint16_t*)(buf + X::Cs) + lt * (16u * X::Gw);
        for (uint32_t gl = 0; gl < kw / 64u; gl++) {
          const float sl = f16_to_f32(ss[r_lo * X::Gw + gl]), sh = f16_to_f32(ss[(r_lo + 8u) * X::Gw + gl]);
          uint32_t a[4][4];
#pragma unroll
          for (int jj = 0; jj < 4; jj++) {
            const uint32_t lo = cs[r_lo * X::Steps + gl * 4u + jj] >> (2u * tq), hi = cs[(r_lo + 8u) * X::Steps + gl * 4u + jj] >> (2u * tq);
            a[jj][0] = w25_pair(lo & 0x0303u);
            a[jj][1] = w25_pair(hi & 0x0303u);
            a[jj][2] = w25_pair((lo >> 16) & 0x0303u);
            a[jj][3] = w25_pair((hi >> 16) & 0x0303u);
          }
          const unsigned long long* xb = xs64 + (4u * gl) * 32u + lane;
#pragma unroll
          for (int b = 0; b < (int)X::NB; b++) {
            if ((uint32_t)b >= nb_live) break;
            float c[4];
            unsigned long long q = xb[b * (int)(X::Steps * 32u)];
            mma_f16_new(c, a[0], (uint32_t)q, (uint32_t)(q >> 32));
            q = xb[b * (int)(X::Steps * 32u) + 32];
            mma_f16_acc(c, a[1], (uint32_t)q, (uint32_t)(q >> 32));
            q = xb[b * (int)(X::Steps * 32u) + 64];
            mma_f16_acc(c, a[2], (uint32_t)q, (uint32_t)(q >> 32));
            q = xb[b * (int)(X::Steps * 32u) + 96];
            mma_f16_acc(c, a[3], (uint32_t)q, (uint32_t)(q >> 32));
            tot[j][b][0] = fmaf(sl, c[0], tot[j][b][0]);
            tot[j][b][1] = fmaf(sl, c[1], tot[j][b][1]);
            tot[j][b][2] = fmaf(sh, c[2], tot[j][b][2]);
            tot[j][b][3] = fmaf(sh, c[3], tot[j][b][3]);
          }
        }
      }
      if (NBUF == 1u) __syncthreads();
    }
    if (NBUF == 2u) __syncthreads();

    /* The lane holds rows r_lo, r_lo + 8 of its tiles and, per batch, routes 2tq, 2tq + 1. Then the
     * warps deal out the lines of four routes each: lane 8j + o has values 8o … 8o + 7 of the j-th. */
    const uint32_t oct = lane & 7u, jr = lane >> 3;
    for (uint32_t rd = 0; rd * X::Red < nb_live * 8u; rd++) {
#pragma unroll
      for (int j = 0; j < (int)TPW; j++) {
#pragma unroll
        for (int b = 0; b < (int)X::NB; b++) {
          if ((uint32_t)b * 8u >= rd * X::Red && (uint32_t)b * 8u < (rd + 1u) * X::Red) {
            float* dst = red + ((uint32_t)b * 8u - rd * X::Red + 2u * tq) * X::Rs + (j * kXgW + warp) * 16u + r_lo;
            dst[0] = tot[j][b][0];
            dst[X::Rs] = tot[j][b][1];
            dst[8] = tot[j][b][2];
            dst[X::Rs + 8u] = tot[j][b][3];
          }
        }
      }
      __syncthreads();
      const uint32_t left = min(X::Red, cnt - rd * X::Red); /* at least 1: the last batch has a route */
      for (uint32_t i = warp; i < (left + 3u) / 4u * X::Chunks; i += kXgW) {
        const uint32_t ch = i % X::Chunks, rr = i / X::Chunks * 4u + jr;
        const uint32_t m = rd * X::Red + rr, n = sub * X::Cols + ch * 64u + oct * 8u;
        bool ok = m < cnt && n < p.n;
        uint32_t t = 0, sl = 0;
        if (m < cnt) {
          t = (uint32_t)p.g_token[ent0 + m];
          sl = (uint32_t)p.g_slot[ent0 + m];
          ok = ok && t < p.rows && sl < p.top_k;
        }
        const uint64_t at = ((uint64_t)t * p.top_k + sl) * p.n + n;
        const float4* src = (const float4*)(red + rr * X::Rs + ch * 64u + oct * 8u);
        const float4 lo = src[0], up = src[1];
        float v[8] = {lo.x, lo.y, lo.z, lo.w, up.x, up.y, up.z, up.w};
        if (STAGE == 1) {
          if (clamp.s > 0.0f) {
#pragma unroll
            for (int q = 0; q < 8; q++) {
              const float c = clamp_tanh(v[q], clamp);
              v[q] = c * c * 0.25f;
            }
          } else { /* a clamp that is not a power of two */
#pragma unroll
            for (int q = 0; q < 8; q++) v[q] = clamped_relu2_f32(v[q], p.clamp) * 0.25f;
          }
          /* Factors of ±1 in a fused multiply-add: the sum or the difference, rounded once as either is. */
#pragma unroll
          for (int q = 0; q < 8; q += 2) {
            const float a = v[q], b = v[q + 1] * sgn[q + 1];
            v[q] = fmaf(a, sgn[q], b);
            v[q + 1] = fmaf(a, sgn[q], -b);
          }
#pragma unroll
          for (int st = 2; st < 8; st *= 2) {
#pragma unroll
            for (int q = 0; q < 8; q++) {
              if (q & st) continue;
              const float a = v[q], b = v[q + st];
              v[q] = a + b;
              v[q + st] = a - b;
            }
          }
#pragma unroll
          for (int st = 0; st < 3; st++) {
#pragma unroll
            for (int q = 0; q < 8; q++) v[q] = fmaf(v[q], own[st], __shfl_xor_sync(0xFFFFFFFFu, v[q], 1 << st));
          }
          if (ok) {
            *(uint4*)(p.h + at) = make_uint4(pack_f16(v[0] * 0.125f, v[1] * 0.125f), pack_f16(v[2] * 0.125f, v[3] * 0.125f),
                                             pack_f16(v[4] * 0.125f, v[5] * 0.125f), pack_f16(v[6] * 0.125f, v[7] * 0.125f));
          }
        } else if (ok) {
          const float wgt = p.g_weight[ent0 + m];
          float4* const y = (float4*)(p.y + at);
          y[0] = make_float4(v[0] * wgt * 4.0f, v[1] * wgt * 4.0f, v[2] * wgt * 4.0f, v[3] * wgt * 4.0f);
          y[1] = make_float4(v[4] * wgt * 4.0f, v[5] * wgt * 4.0f, v[6] * wgt * 4.0f, v[7] * wgt * 4.0f);
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

/* A decode window: a stage of an expert as whole lines, W25 or MXFP4.
 *
 * A code line is 32 words. A W25 word is 16 two-bit codes of one row, and four consecutive words
 * are one 64-column scale group, so a line is eight groups ("quads") in row-major order and lanes
 * 4q … 4q+3 hold quad q. A lane keeps its own word. In `mma.m16n8k16` a lane supplies elements of
 * A rows lane/4 and lane/4 + 8 and of B column lane/4, at the same four K positions; with the
 * lane's codes as A (through the FP16 codebook) and the activations of the same columns as B,
 * element (q, q) of the result is Σ code · x over the columns the four lanes of quad q presented.
 * Four MMAs walk the 16 codes of every word, and the diagonal — lane 4q + q/2, component q mod 2 —
 * holds the eight group sums of the line. The off-diagonal products (codes of one group against
 * activations of another) are computed and ignored.
 *
 * Two lines share the MMAs and the B loads: line `li` in A rows 0–7 and, in A rows 8–15, the line
 * that holds the same columns RG rows further down (element (q + 8, q), component 2 + q mod 2). RG
 * is the least number of rows that ends on a line: 1, or 2 where a row is an odd number of half
 * lines (W25's W1, 12 groups). A warp's rows are therefore walked 2·RG at a time, and each keeps
 * the order of sums it has alone.
 *
 * MXFP4 is the same with 8-column words: a byte is two E2M1 codes (`fp4_pair`, the FP16 pairs of
 * `k_expert`'s table), four words are one 32-column group with an E8M0 scale, and two MMAs walk a
 * word (bytes 2u and 2u + 1 against the activations of the same columns).
 *
 * Activations are staged once per item as xs[v][w] = x32[P·w + v], P the FP16 column pairs of a
 * word (8, MXFP4 4), so the B loads of a warp hit 32 banks. Scales are stored in the same
 * row-major order as quads: one scale line per eight code lines (MXFP4 sixteen: a byte a group).
 * A warp's rows have at most kScaleLines of them, all held in registers; a quad's scale comes from
 * the lane that holds it by one shuffle. A diagonal lane adds its group sums per row (a line
 * touches at most two rows, since a row has at least eight groups) and a warp reduction closes
 * each row into rs[row].
 *
 * STAGE 1: an item is one 64-row block of W1 (a warp takes 16 rows; W25 rotates it) for up to EP
 * routes of one expert (over a window, rows that chose it: EP = kLineShare), then
 * `clamped_relu2 · 0.25` and, for W25, the rotation per route. A line is loaded and its codes are
 * decoded once for all of them; every route has its own activations, MMAs and sums, in the order a
 * route alone has them, so each comes out bit for bit as it does alone. STAGE 2: an item is 16
 * rows of W2 (a warp takes 4) for one route: its activations are 8 KB a route, and staging several
 * would cost the stage its occupancy.
 *
 * A persistent grid takes the items from the stage's queue, a counter in device memory. Beside the
 * mixer's kernels on the other lane a block may get its place late; with the items dealt out
 * beforehand (item = block + round · blocks) it still had its whole share to do when the others had
 * left. Thread 0 takes the next item while the block finishes the one before. The stages run in
 * turn, and block 0 of each sets the other's counter back to zero. Which block runs an item changes
 * no bit of it. Shared, 4-byte words:
 * xs[EP][P][k/(2P)] | rs[EP][OUT] | red[EP][OUT] | slots[EP] | take | pre[2·(maxg + 1)].
 *
 * The launcher checks what this relies on: records, their four parts and the tensor itself are
 * line-aligned, a row has at least eight groups, and a warp's rows end on a scale line and take at
 * most kScaleLines of them. */
template <int FMT, int STAGE, uint32_t EP, uint32_t RG>
__global__ void __launch_bounds__(128) k_expert_line(ExpP p) {
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr bool W25 = FMT == X_W25;
  constexpr uint32_t RW = STAGE == 1 ? 16u : 4u, OUT = 4u * RW;
  constexpr uint32_t WC = W25 ? 16u : 8u;     /* columns of a code word */
  constexpr uint32_t PW = WC / 2u;            /* FP16 column pairs of a word */
  constexpr uint32_t SL = W25 ? 8u : 16u;     /* code lines a scale line serves */
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / (4u * WC), kw = p.k / WC;
  uint32_t* xs = smem;
  float* rs = (float*)(xs + EP * PW * kw);
  float* red = rs + EP * OUT;
  uint32_t* slots = (uint32_t*)(red + EP * OUT);
  uint32_t* take = slots + EP; /* the block's next item */
  uint32_t* pre = take + 1;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  const uint32_t subs = p.n / OUT;

  if (tid == 0) {
    /* Items and entries before each group; every EP routes of a group are `subs` items. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += (c + EP - 1u) / EP * subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
    /* Blocks for as few rounds as the grid allows, every round as wide as the others: a last round
     * of a few blocks does not fill the memory system (M1_NOTES.md §5.2), and each block stages
     * activations of its own. Every block of the grid at work: 0.8% fewer tokens a second at c1. */
    const uint32_t rounds = (items + gridDim.x - 1u) / gridDim.x;
    const uint32_t active = rounds ? (items + rounds - 1u) / rounds : 0u;
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = blockIdx.x < active ? atomicAdd(p.next, 1u) : 0xFFFFFFFFu;
  }
  if (STAGE == 1 && blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint32_t q = lane >> 2, tq = lane & 3u;
  const bool diag = tq == (q >> 1);
  const uint32_t nl = RW * p.k / (32u * WC); /* code lines of a warp's RW rows */
  const uint32_t lg = RG * G / 8u;           /* code lines of RG rows */

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    uint32_t nx = 0u; /* thread 0: the item after this one */
    uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
    while (hi - gi > 1u) {
      const uint32_t mid = (gi + hi) / 2u;
      if (pre[2u * mid] <= item) {
        gi = mid;
      } else {
        hi = mid;
      }
    }
    const uint32_t local = item - pre[2u * gi], sub = local % subs;
    const uint32_t ent0 = pre[2u * gi + 1u] + local / subs * EP;
    const uint32_t n_ent = min(EP, pre[2u * gi + 3u] - ent0);
    const uint32_t e = (uint32_t)p.g_expert[gi];
    /* The item's routes, in their order in the group; a route out of range is left out, as it
     * was when every route was an item. */
    uint32_t live = 0u;
#pragma unroll
    for (uint32_t j = 0; j < EP; j++) {
      if (j < n_ent && e < p.n_experts) {
        const uint32_t t = (uint32_t)p.g_token[ent0 + j], s = (uint32_t)p.g_slot[ent0 + j];
        if (t < p.rows && s < p.top_k) live |= 1u << j;
      }
    }
    if (!live) {
      __syncthreads();
      if (tid == 0) take[0] = atomicAdd(p.next, 1u);
      __syncthreads();
      continue;
    }
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
    const uint32_t r_a = sub * OUT + warp * RW;
    const uint32_t* cl = (const uint32_t*)(rec + p.off_codes + (uint64_t)r_a * (p.k / (W25 ? 4u : 2u)));
    const uint32_t* sl = (const uint32_t*)(rec + p.off_scales + (uint64_t)r_a * G * (W25 ? 2u : 1u));
    /* The warp's scale lines and first code lines are on their way while the block stages the
     * activations, and each later pair of lines kLineAhead pairs before it is consumed. */
    uint32_t sr[kScaleLines];
#pragma unroll
    for (uint32_t d = 0; d < kScaleLines; d++) sr[d] = d * SL < nl ? K06_LDW(sl + d * 32u + lane) : 0u;
    /* The lines come in pairs (li, li + lg): the same columns of rows RG apart. `fi`, `fl` walk the
     * pairs being requested, `li`, `l` those being consumed. */
    uint32_t fi = 0u, fl = 0u;
    uint32_t wa[kLineAhead], wb[kLineAhead];
    auto fetch = [&](uint32_t d) {
      if (fi < nl) {
        wa[d] = K06_LDW(cl + fi * 32u + lane);
        wb[d] = K06_LDW(cl + (fi + lg) * 32u + lane);
      }
      fi++;
      if (++fl == lg) {
        fl = 0u;
        fi += lg;
      }
    };
#pragma unroll
    for (uint32_t d = 0; d < kLineAhead; d++) {
      wa[d] = wb[d] = 0u;
      fetch(d);
    }
#pragma unroll
    for (uint32_t j = 0; j < EP; j++) {
      if ((live >> j) & 1u) {
        const uint64_t slot = (uint64_t)p.g_token[ent0 + j] * p.top_k + (uint32_t)p.g_slot[ent0 + j];
        const uint32_t* x32 = (const uint32_t*)(p.x + (STAGE == 1 ? (uint64_t)p.g_token[ent0 + j] : slot) * p.k);
        uint32_t* xj = xs + j * PW * kw;
        for (uint32_t i = tid; i < p.k / 2u; i += 128u) xj[(i % PW) * kw + i / PW] = x32[i];
        if (tid == 0) slots[j] = (uint32_t)slot;
      }
    }
    __syncthreads();

    uint32_t li = 0u, l = 0u, g0 = 0u, row0 = 0u; /* line li's first quad is group g0 of row r_a + row0 */
    float acc[EP][2][RG];                         /* a route's share of rows row0 (+ 1), of either line */
#pragma unroll
    for (uint32_t j = 0; j < EP; j++)
#pragma unroll
      for (uint32_t h = 0; h < RG; h++) acc[j][0][h] = acc[j][1][h] = 0.0f;
    while (li < nl) {
      const uint32_t w0 = wa[0], w1 = wb[0];
#pragma unroll
      for (uint32_t d = 0; d + 1u < kLineAhead; d++) {
        wa[d] = wa[d + 1u];
        wb[d] = wb[d + 1u];
      }
      fetch(kLineAhead - 1u);
      uint32_t gq = g0 + q;
      const bool nxt = RG > 1u && gq >= G;    /* the quad belongs to the row after row0 */
      if (nxt) gq -= G;
      const uint32_t wr = gq * 4u + tq; /* the word's place in its row: columns WC·wr … WC·wr + WC − 1 */
      constexpr uint32_t NM = W25 ? 4u : 2u; /* MMAs a pair of words takes */
      uint32_t a[NM][4];
#pragma unroll
      for (uint32_t u = 0; u < NM; u++) {
        if (W25) {
          w25_fragment(a[u], w0, w1, u);
        } else {
          a[u][0] = fp4_pair((w0 >> (16u * u)) & 255u);
          a[u][1] = fp4_pair((w1 >> (16u * u)) & 255u);
          a[u][2] = fp4_pair((w0 >> (16u * u + 8u)) & 255u);
          a[u][3] = fp4_pair((w1 >> (16u * u + 8u)) & 255u);
        }
      }
      float sc[2];
#pragma unroll
      for (uint32_t h = 0; h < 2u; h++) {
        const uint32_t ln = li + h * lg, at = ln / SL;
        uint32_t sreg = sr[0];
#pragma unroll
        for (uint32_t d = 1; d < kScaleLines; d++) sreg = at == d ? sr[d] : sreg;
        if (W25) {
          const uint32_t sw = __shfl_sync(0xFFFFFFFFu, sreg, 4u * (ln & 7u) + (q >> 1));
          sc[h] = f16_to_f32((uint16_t)((q & 1u) ? sw >> 16 : sw));
        } else {
          const uint32_t sw = __shfl_sync(0xFFFFFFFFu, sreg, 2u * (ln & 15u) + (q >> 2));
          sc[h] = e8m0_value((sw >> (8u * (q & 3u))) & 255u);
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < EP; j++) {
        if ((live >> j) & 1u) {
          const uint32_t* xj = xs + j * PW * kw;
          float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (uint32_t u = 0; u < NM; u++) {
            /* W25: pairs u and 4 + u of the word; MXFP4: pairs 2u and 2u + 1. */
            const uint32_t b[2] = {xj[(W25 ? u : 2u * u) * kw + wr], xj[(W25 ? 4u + u : 2u * u + 1u) * kw + wr]};
            mma_m16n8k16(c, a[u], b);
          }
          const float v0 = diag ? sc[0] * ((q & 1u) ? c[1] : c[0]) : 0.0f;
          const float v1 = diag ? sc[1] * ((q & 1u) ? c[3] : c[2]) : 0.0f;
          if (!nxt) {
            acc[j][0][0] += v0;
            acc[j][1][0] += v1;
          } else {
            acc[j][0][RG - 1u] += v0;
            acc[j][1][RG - 1u] += v1;
          }
        }
      }
      g0 += 8u;
      if (g0 >= G) { /* row0 is complete, in both lines: the warp's sums, then the next row takes its place */
#pragma unroll
        for (uint32_t j = 0; j < EP; j++) {
          if ((live >> j) & 1u) {
            const float s0 = warp_sum(acc[j][0][0]), s1 = warp_sum(acc[j][1][0]);
            if (lane == 0) {
              rs[j * OUT + warp * RW + row0] = s0;
              rs[j * OUT + warp * RW + row0 + RG] = s1;
            }
          }
#pragma unroll
          for (uint32_t h = 0; h + 1u < RG; h++) {
            acc[j][0][h] = acc[j][0][h + 1u];
            acc[j][1][h] = acc[j][1][h + 1u];
          }
          acc[j][0][RG - 1u] = acc[j][1][RG - 1u] = 0.0f;
        }
        g0 -= G;
        row0++;
      }
      li++;
      if (++l == lg) { /* past the partners of the lines just done */
        l = 0u;
        li += lg;
        row0 += RG;
      }
    }
    if (tid == 0) nx = atomicAdd(p.next, 1u); /* on its way during the epilogue */
    __syncthreads();
    if (STAGE == 1) {
      for (uint32_t i = tid; i < EP * OUT; i += 128u) {
        if ((live >> (i / OUT)) & 1u) red[i] = clamped_relu2_f32(rs[i], p.clamp) * 0.25f;
      }
      __syncthreads();
      for (uint32_t i = tid; i < EP * OUT; i += 128u) {
        const uint32_t j = i / OUT, o = i % OUT;
        if (!((live >> j) & 1u)) continue;
        float v = red[i];
        if (W25) {
          /* numerics::wht64_rotate: H(sign ⊙ v) / 8 over the block's 64 rows. */
          const float* rj = red + j * OUT;
          float acc = 0.0f;
          for (uint32_t r = 0; r < 64u; r++) {
            const uint32_t neg = (uint32_t)((p.wht_mask >> r) & 1ull) ^ (uint32_t)(__popc(r & o) & 1);
            acc += neg ? -rj[r] : rj[r];
          }
          v = acc * 0.125f;
        }
        p.h[(uint64_t)slots[j] * p.n + sub * OUT + o] = f32_to_f16(v);
      }
    } else if (tid < OUT) {
      p.y[(uint64_t)slots[0] * p.n + sub * OUT + tid] = rs[tid] * p.g_weight[ent0] * 4.0f;
    }
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
}

struct RedP {
  float* y;                 /* f32 [rows·top_k, k_lat] */
  uint16_t* out;            /* BF16 [rows, k_lat] */
  const uint16_t* weight;   /* BF16 [k_lat] */
  float eps;
  uint32_t k_lat, top_k, skip_norm;
};

/* w25_reduce_norm: zero-fills the slots without a route, then out[row] = RMSNorm(Σ_slots y).
 * One block per row. Shared: sum[k_lat] | partial[8]. */
__global__ void __launch_bounds__(256) k_expert_reduce(RedP p) {
  spk_pdl_entry();
  extern __shared__ float sum_s[];
  const uint32_t tid = threadIdx.x, t = blockIdx.x, KL = p.k_lat;
  float* part = sum_s + KL;
  float* y = p.y + (uint64_t)t * p.top_k * KL;
  uint32_t absent = 0;
  for (uint32_t s = 0; s < p.top_k; s++) {
    if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent) absent |= 1u << s;
  }
  __syncthreads();
  float sq = 0.0f;
  for (uint32_t j = tid; j < KL; j += 256u) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < p.top_k; s++) {
      if ((absent >> s) & 1u) {
        y[(uint64_t)s * KL + j] = 0.0f;
      } else {
        acc += y[(uint64_t)s * KL + j];
      }
    }
    sum_s[j] = acc;
    sq += acc * acc;
  }
  if (p.skip_norm) return;
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  if ((tid & 31u) == 0) part[tid >> 5] = sq;
  __syncthreads();
  float ms = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) ms += part[w];
  const float r = 1.0f / sqrtf(ms / (float)KL + p.eps);
  for (uint32_t j = tid; j < KL; j += 256u) {
    p.out[(uint64_t)t * KL + j] = f32_to_bf16(sum_s[j] * r * bf16_to_f32(p.weight[j]));
  }
}

template <int FMT, int STAGE, int NB>
SpkStatus launch_stage(SpkRt* rt, const ExpP& p, const char* what) {
  constexpr uint32_t TILES = STAGE == 1 ? 4u : 1u, CAP = 8u * NB;
  const uint32_t subs = STAGE == 1 ? (p.n + 63u) / 64u : p.n / 16u;
  /* Most items a record can hold: one chunk per group plus one per CAP routes. */
  const uint64_t worst = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / CAP) * subs;
  const uint32_t cap = (uint32_t)rt->sm_count * 8u;
  const uint32_t blocks = (uint32_t)(worst < cap ? worst : cap);
  const uint32_t smem = 4u * (256u + 4u * 32u * NB * 4u + CAP * 16u * TILES + 2u * (p.maxg + 1u));
  /* Not a dependent launch, like the line stages below (the drafter's K08 runs here: a K = 2 step
   * is 0.10 ms shorter for it). */
  spk_launch_alone(rt, k_expert<FMT, STAGE, NB>, blocks, 128, smem, p);
  return spk_launched(rt, STAGE == 1 ? "expert W1" : "expert W2");
}

template <int FMT, int STAGE, uint32_t EP, uint32_t RG>
SpkStatus launch_line_ep(SpkRt* rt, const ExpP& p) {
  constexpr uint32_t OUT = STAGE == 1 ? 64u : 16u;
  const uint64_t worst = (uint64_t)p.rows * p.top_k * (p.n / OUT);
  const uint32_t smem = 4u * (EP * (p.k / 2u + 2u * OUT) + EP + 1u + 2u * (p.maxg + 1u));
  /* One item per block when the device holds them, and no more blocks than it holds at once: a
   * block placed only when another has left comes when the queue is all but empty. */
  int per_sm = 0;
  SPK_CUDA(rt, cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_expert_line<FMT, STAGE, EP, RG>, 128, smem));
  const uint32_t cap = (uint32_t)rt->sm_count * (uint32_t)(per_sm > 0 ? per_sm : 1);
  const uint32_t blocks = (uint32_t)(worst < cap ? worst : cap);
  /* A window of several rows is not a dependent launch (spk_launch_alone): its items take more
   * than one round, W2 wants all ten of its blocks on every SM, and when they were placed while
   * W1's were leaving, a window whose items filled the grid (ten routes a row) took 297 µs
   * instead of 262 µs at three rows. Over a K = 2 step the two line stages are 0.16 ms shorter
   * this way. One row is one round and stays dependent: placed early it saves 1.4 µs a call. */
  if (p.rows > 1u) {
    spk_launch_alone(rt, k_expert_line<FMT, STAGE, EP, RG>, blocks, 128, smem, p);
  } else {
    spk_launch(rt, k_expert_line<FMT, STAGE, EP, RG>, blocks, 128, smem, p);
  }
  return spk_launched(rt, STAGE == 1 ? "expert W1 lines" : "expert W2 lines");
}

/* W1 over a window takes up to three routes of an expert in one item — the rows of a K = 2 window
 * that chose it share its lines. One row, and W2, take one route an item: a block for three holds 64
 * registers, not 40 (8 blocks an SM, not 12), and a row alone has no route to share. Three rows of
 * eight routes whose experts number 20 (18, 14, 8): 188.2 µs a call against 196.7 (183.1, 173.6,
 * 145.3) one route an item; 216 µs either way when no expert is shared. */
template <int FMT, int STAGE>
SpkStatus launch_line(SpkRt* rt, const ExpP& p) {
  /* Rows whose lines start at a line: every row, or (W25's W1) every second. */
  const bool two = (p.k / (FMT == X_W25 ? 64u : 32u)) % 8u != 0;
  if constexpr (STAGE == 1) {
    if (p.rows > 1u) return two ? launch_line_ep<FMT, STAGE, kLineShare, 2u>(rt, p) : launch_line_ep<FMT, STAGE, kLineShare, 1u>(rt, p);
  }
  return two ? launch_line_ep<FMT, STAGE, 1u, 2u>(rt, p) : launch_line_ep<FMT, STAGE, 1u, 1u>(rt, p);
}

constexpr uint32_t kXgSmemLimit = 98304;

/* W1 (4,096 rows): one tile per warp. W2 (768 rows): two. Both read 256-column windows, one at a time
 * (see k_expert_gemm). */
template <int STAGE>
struct XgPlan {
  static constexpr uint32_t TPW = STAGE == 1 ? 1u : 2u, KW = 256u, NBUF = 1u;
  using X = Xg<TPW, KW, NBUF>;
  static uint32_t smem(uint32_t maxg) { return 4u * (NBUF * X::Buf + 2u * (maxg + 1u)); }
};

/* What the cp.async staging of `k_expert_gemm` relies on: 16-byte code pieces and 4-byte scale
 * pairs (both stages' K a multiple of 128), with records and their code and scale parts aligned; and
 * its epilogue on results that move by 16 bytes. */
bool xg_fits(const ExpP& w1, const ExpP& w2) {
  return w1.n % 128u == 0 && w1.k % 128u == 0 && ((uintptr_t)w1.rec | w1.stride | w1.off_codes | w2.off_codes) % 16u == 0 && ((uintptr_t)w1.h | (uintptr_t)w1.y) % 16u == 0 &&
         (w1.off_scales | w2.off_scales) % 4u == 0 && XgPlan<1>::smem(w1.maxg) <= kXgSmemLimit && XgPlan<2>::smem(w1.maxg) <= kXgSmemLimit;
}

template <int STAGE>
SpkStatus launch_gemm(SpkRt* rt, const ExpP& p) {
  using P = XgPlan<STAGE>;
  constexpr auto kernel = k_expert_gemm<STAGE, P::TPW, P::KW, P::NBUF>;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXgSmemLimit));
    allowed = true;
  }
  /* One block per SM; fewer when the window has fewer items. */
  const uint64_t worst = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / P::X::Rows) * ((p.n / 16u + kXgW * P::TPW - 1u) / (kXgW * P::TPW));
  const uint32_t blocks = (uint32_t)(worst < (uint64_t)rt->sm_count ? worst : (uint64_t)rt->sm_count);
  ClampP clamp;
  clamp.set(p.clamp);
  spk_launch(rt, kernel, blocks, kXgW * 32u, P::smem(p.maxg), p, clamp);
  return spk_launched(rt, STAGE == 1 ? "expert W1 gemm" : "expert W2 gemm");
}

/* What `k_expert_line` relies on, for W1 [nm, kl] (a warp takes 16 rows) and W2 [kl, nm] (4 rows):
 * line-aligned parts, at least eight groups a row, and a warp's rows ending on a scale line (32
 * words: 64 W25 scales, 128 MXFP4 ones). */
template <int FMT>
static bool lines_fit(const ExpP& w1, const ExpP& w2) {
  if (((uintptr_t)w1.rec | w1.stride | w1.off_scales | w2.off_codes | w2.off_scales) & 127u) return false;
  const uint32_t gc = FMT == X_W25 ? 64u : 32u, per_line = FMT == X_W25 ? 64u : 128u;
  const uint32_t g1 = w1.k / gc, g2 = w2.k / gc;
  return g1 >= 8u && (16u * g1) % per_line == 0 && 16u * g1 <= kScaleLines * per_line && g2 >= 8u && (4u * g2) % per_line == 0 && 4u * g2 <= kScaleLines * per_line;
}

/* `FMT` is what the kernels read, `REC` what the records are. The two differ for records of format 22 that k08_s2.cu
 * has no kernel for (another geometry, or off a line boundary): each begins with a whole MXFP4 record, which is read
 * like any other. */
template <int FMT, int REC = FMT>
SpkStatus launch_experts(SpkRt* rt, const SpkExpertArgs* a, const char* what, uint32_t line_rows) {
  if (a->chunk_rows != 0 && a->chunk_rows < a->rows) { /* h has no slot for every route: a pass for k07_ring.cu, or an error */
    SPK_REQUIRE(rt, FMT == X_W25, "%s: h has room for %u of %u rows", what, a->chunk_rows, a->rows);
    return spk_expert_ring(rt, a, (char*)rt->expert_next + 4u * SPK_EXPERT_NEXT_BYTES);
  }
  ExpP p1, p2;
  SPK_TRY(expert_stages<REC>(rt, a, what, p1, p2));
  if (a->rows <= line_rows && lines_fit<FMT>(p1, p2)) {
    /* A call of kLineRows is a prefill's (K07), which has kernels of its own for more rows. */
    const bool batch = line_rows > kLineRows && spk_expert_batch_takes(a);
    if (a->flags & SPK_EXPERT_PREFILL) { /* a few rows of a prefill (K08): what more of them take, below */
      SPK_TRY((launch_stage<FMT, 1, 4>(rt, p1, what)));
      SPK_TRY((spk_by_column(a->experts) ? spk_columns_w2(rt, a, false, false) : launch_stage<FMT, 2, 4>(rt, p2, what)));
      return spk_expert_reduce_launch(rt, a, p1.k);
    }
    SpkStatus s = batch ? spk_expert_batch(rt, a) : spk_mxfp4_batch_takes(a) ? spk_mxfp4_batch_w1(rt, a) : launch_line<FMT, 1>(rt, p1);
    if (!batch && s == SPK_OK) s = spk_by_column(a->experts) ? spk_columns_w2(rt, a, true, true) : launch_line<FMT, 2>(rt, p2);
    if (s != SPK_OK) { /* W1's queue is W2's to set back; a capture that failed never runs */
      if (!rt->capturing) (void)cudaMemsetAsync(p1.next, 0, 2u * SPK_EXPERT_NEXT_BYTES, spk_stream(rt));
      return s;
    }
  } else if (line_rows > kLineRows && a->rows <= 8u && !(a->flags & SPK_EXPERT_PREFILL)) {
    SPK_TRY((launch_stage<FMT, 1, 1>(rt, p1, what)));
    SPK_TRY((launch_stage<FMT, 2, 1>(rt, p2, what)));
  } else if (FMT == X_W25 && xg_fits(p1, p2)) {
    SPK_TRY(launch_gemm<1>(rt, p1));
    SPK_TRY(launch_gemm<2>(rt, p2));
  } else if (FMT == X_MXFP4 && a->rows > kDraftRows && spk_mxfp4_prefill_takes(a)) {
    return spk_mxfp4_prefill(rt, a); /* a prefill pass: k08_prefill.cu */
  } else {
    SPK_TRY((launch_stage<FMT, 1, 4>(rt, p1, what)));
    SPK_TRY((spk_by_column(a->experts) ? spk_columns_w2(rt, a, false, false) : launch_stage<FMT, 2, 4>(rt, p2, what)));
  }
  return spk_expert_reduce_launch(rt, a, p1.k);
}

}  // namespace

/* Also the last stage of L2 (l2_sparse_w2.cu), which therefore reduces exactly as K08 does. */
SpkStatus spk_expert_reduce_launch(SpkRt* rt, const SpkExpertArgs* a, uint32_t k_lat) {
  RedP r;
  r.y = (float*)a->y;
  r.out = (uint16_t*)a->out;
  r.weight = (const uint16_t*)a->latent_norm_weight;
  r.eps = a->eps;
  r.k_lat = k_lat;
  r.top_k = a->top_k;
  r.skip_norm = (a->flags & 1u) ? 1u : 0u;
  spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);
  return spk_launched(rt, "expert reduce_norm");
}

extern "C" SpkStatus spk_k_w25_decode(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K06");
  return launch_experts<X_W25>(rt, a, "K06 w25_decode", kStepRows);
}

extern "C" SpkStatus spk_k_w25_prefill(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K07");
  return launch_experts<X_W25>(rt, a, "K07 w25_prefill", kLineRows);
}

extern "C" SpkStatus spk_k_mxfp4_moe(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K08");
  if (spk_s2_takes(a)) return spk_s2_experts(rt, a, kDraftRows); /* packed scales: k08_s2.cu */
  if (a->experts.format == SPK_FMT_MXFP4_S2) return launch_experts<X_MXFP4, X_MXFP4_S2>(rt, a, "K08 mxfp4_moe", kDraftRows);
  return launch_experts<X_MXFP4>(rt, a, "K08 mxfp4_moe", kDraftRows);
}

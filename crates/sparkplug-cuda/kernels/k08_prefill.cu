/* SPDX-License-Identifier: Apache-2.0 */

/* k08_prefill.cu — K08 over the rows of a prefill pass: the blocked GEMM of K07 (`k_expert_gemm`,
 * k06_experts.cu) for MXFP4 records of [4096, 768], with the bits of `k_expert<X_MXFP4, ·, 4>`, which it
 * replaces above a step's rows.
 *
 * `k_expert` has eight blocks of four warps on an SM, and an item of it is 32 routes by 64 output rows of W1
 * or 16 of W2: the lines of an expert's record and of its routes travel to an SM again for each such item. Here
 * one block of 24 warps an SM takes 96 routes by 384 rows of W1, or 48 routes by 384 rows of W2, a window of
 * columns at a time, from the stage's queue. 5,960 rows of real routes, both stages and the reduction: 17.8 ms
 * against 91.0 (docs/CUDA_KERNELS.md, K08).
 *
 * Of experts whose W2 is stored by column, W1 is computed here and W2 in k08_columns.cu, with the same bits.
 *
 * Every sum keeps `k_expert`'s order, so a row has the same bits whichever kernel takes its pass:
 *   a scale group (32 columns) is two MMAs chained from zero, scaled into the row's sum;
 *   W1's sum runs over all groups; W2's four ranges of 1,024 columns are summed one by one, and their sums
 *   are then added to 0 in the order of the ranges.
 *
 * Per window (W1 192 columns, W2 256) the block stages, by cp.async,
 *   cs   the code bytes of its tiles, [tile][32-column group][row]: 16 bytes a cell, so that the 32 lanes of an
 *        A fragment's load find 32 banks;
 *   ss   the scales of the tiles' rows, a byte a group (W1: all 24 of a row, once an item);
 *   xs   the routes' FP16 activations as B fragments, as `k_expert_gemm` has them.
 * Weights and h come from DRAM once a pass, and their lines are asked for in L2 one or two lines ahead of the
 * window that reads them; in the item's last windows those of the next item are.
 *
 * Shared memory, in 4-byte words: cs | ss | xs (all three then red) | rix[routes] | ctl[4] | pre[2·(maxg + 1)]. */
#include "k06_experts.cuh"

namespace {

constexpr uint32_t kPfW = 24;             /* warps, and tiles of 16 rows, of a block */
constexpr uint32_t kPfMid = 4096, kPfLat = 768;
constexpr uint32_t kPfRed = 48;           /* routes the epilogue takes a round */
constexpr uint32_t kPfSmemLimit = 98304;

template <int STAGE>
struct Pf {
  static constexpr uint32_t N = STAGE == 1 ? kPfMid : kPfLat, K = STAGE == 1 ? kPfLat : kPfMid;
  static constexpr uint32_t Rows = STAGE == 1 ? 96u : 48u, NB = Rows / 8u; /* routes of an item, batches of 8 */
  static constexpr uint32_t KW = STAGE == 1 ? 96u : 256u;                 /* columns of a window (STAGE 1 double-buffered: 2 * 96 = 192) */
  static constexpr uint32_t NBuf = STAGE == 1 ? 2u : 1u;
  static constexpr uint32_t Steps = KW / 16u, Grp = KW / 32u;             /* k-steps and scale groups of a window */
  static constexpr uint32_t Tiles = N / 16u, Subs = (Tiles + kPfW - 1u) / kPfW, Cols = kPfW * 16u;
  static constexpr uint32_t Rb = K / 2u, G = K / 32u;                     /* code bytes and scale groups of a row */
  static constexpr uint32_t ScG = STAGE == 1 ? G : Grp;                   /* scale groups staged at a time */
  static constexpr uint32_t Range = STAGE == 1 ? K : K / 4u;              /* columns that are summed by themselves */
  static constexpr uint32_t Ahead = STAGE == 1 ? 1u : 2u;                 /* code lines asked for in L2 ahead */
  static constexpr uint32_t Cs = kPfW * 16u * Grp * 4u, Ss = kPfW * 16u * ScG / 4u, Xs = Rows * KW / 2u;
  static constexpr uint32_t Buf = Cs + Xs;                                /* words of one (cs | xs) window buffer */
  static constexpr uint32_t Rs = Cols + 4u;                               /* epilogue: words of a route, the four */
  static constexpr uint32_t Chunks = Cols / 64u;                          /* rows a warp stores in other banks */
  static constexpr uint32_t StageArea = NBuf * Buf + Ss;
  static constexpr uint32_t Area = StageArea > kPfRed * Rs ? StageArea : kPfRed * Rs;
  static constexpr uint32_t TokWords = STAGE == 1 ? Rows : 0u;
  static uint32_t smem(uint32_t maxg) { return 4u * (Area + Rows + TokWords + 4u + 2u * (maxg + 1u)); }
  static_assert(Steps > 0u && K % KW == 0 && Range % KW == 0 && (STAGE == 1 || Grp % 2u == 0) && Rows % kPfRed == 0 && Rows % kPfW == 0, "the maps of k_expert_mxfp4_gemm");
};

/* Two E2M1 codes, the low and the high nibble of a byte, as an FP16 pair: exact.
 * One native instruction on sm_121a; software fallback for plain compute_121 PTX pass. */
__device__ __forceinline__ uint32_t pf_pair(uint32_t b) {
  uint32_t v;
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1210
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(v) : "r"(b));
#else
  const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 7u) << 4) | ((b & 0x70u) << 8));
  v = mag | ((b & 8u) << 12) | ((b & 0x80u) << 24);
#endif
  return v;
}
__device__ __forceinline__ void pf_ldmatrix_x2(uint32_t& b0, uint32_t& b1, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_addr));
}
/* numerics::e8m0_to_f32: 2^(e − 127); e = 0 is the subnormal 2^-127, e = 255 NaN. */
__device__ __forceinline__ float pf_scale(uint32_t e) { return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? e << 23 : 0x00400000u); }

__device__ __forceinline__ void pf_mma_new(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  const float zero = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(zero));
}
__device__ __forceinline__ void pf_mma_acc(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void pf_copy8(void* to, const void* from) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(to)), "l"(from));
}
__device__ __forceinline__ void pf_ask(const void* line) { asm volatile("prefetch.global.L2 [%0];" ::"l"(line)); }

template <int STAGE>
__global__ void __launch_bounds__(kPfW * 32, 1) k_expert_mxfp4_gemm(ExpP p, ClampP clamp) {
  using M = Pf<STAGE>;
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r_lo = lane >> 2, tq = lane & 3u;
  uint32_t *cs = smem, *xs = smem + M::Cs + M::Ss;
  uint8_t* ss = (uint8_t*)(STAGE == 1 ? smem + M::NBuf * M::Buf : smem + M::Cs);
  float* red = (float*)smem;
  uint32_t* rix = smem + M::Area;         /* a route's row of h and y; ~0u: none */
  uint32_t* tok = rix + M::Rows;          /* STAGE 1: token row of p.x; ~0u: none */
  uint32_t* ctl = tok + M::TokWords;      /* the item after this one */
  uint32_t* pre = ctl + 4u;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);

  if (tid == 0) {
    /* Items and entries before each group; a group of c routes is ceil(c / Rows) chunks. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += (c + M::Rows - 1u) / M::Rows * M::Subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
    if (blockIdx.x == 0u) *p.other = 0u;
    ctl[0] = atomicAdd(p.next, 1u);
  }
  if (STAGE == 1) {
    for (uint32_t i = blockIdx.x * (kPfW * 32u) + tid; i < p.rows * p.top_k; i += gridDim.x * (kPfW * 32u)) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  auto group_of = [&](uint32_t item) {
    uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
    while (hi - gi > 1u) {
      const uint32_t mid = (gi + hi) / 2u;
      if (pre[2u * mid] <= item) {
        gi = mid;
      } else {
        hi = mid;
      }
    }
    return gi;
  };
  /* Line `l` of the code rows of this warp's tile in part `sub` of record `rec`, into L2. */
  auto ahead = [&](const uint8_t* rec, uint32_t sub, uint32_t l) {
    const uint32_t tile = sub * kPfW + warp;
    if (lane < 16u && l * 128u < M::Rb && tile < M::Tiles) pf_ask(rec + p.off_codes + ((uint64_t)tile * 16u + lane) * M::Rb + l * 128u);
  };

  for (uint32_t item = ctl[0]; item < total;) {
    const uint32_t gi = group_of(item);
    const uint32_t local = item - pre[2u * gi], chunk = local / M::Subs, sub = local % M::Subs;
    const uint32_t ent0 = pre[2u * gi + 1u] + chunk * M::Rows;
    const uint32_t cnt = min(M::Rows, pre[2u * gi + 3u] - ent0), nb_live = (cnt + 7u) / 8u;
    const uint32_t e = (uint32_t)p.g_expert[gi];
    __syncthreads();                              /* everyone has its item */
    if (tid == 0) ctl[0] = atomicAdd(p.next, 1u); /* on its way during this one */
    if (e >= p.n_experts) {
      __syncthreads();
      item = ctl[0];
      continue;
    }
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
    const uint32_t tile = sub * kPfW + warp;
    const bool live = tile < M::Tiles;

    /* A range's sums, and the sum of the ranges before it. */
    float tot[M::NB][4], sum[M::NB][STAGE == 1 ? 1 : 4];
#pragma unroll
    for (int b = 0; b < (int)M::NB; b++) tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;

    if constexpr (STAGE == 1) {
      if (tid < M::Rows) {
        uint32_t at = ~0u, tr = ~0u;
        if (tid < cnt) {
          const uint32_t t = (uint32_t)p.g_token[ent0 + tid], s = (uint32_t)p.g_slot[ent0 + tid];
          if (t < p.rows && s < p.top_k) {
            at = t * p.top_k + s;
            tr = t;
          }
        }
        rix[tid] = at;
        tok[tid] = tr;
      }
      if (live && lane < M::G) cp_async16(ss + (warp * M::G + lane) * 16u, rec + p.off_scales + ((uint64_t)tile * M::G + lane) * 16u);
#pragma unroll
      for (uint32_t l = 1; l < M::Ahead + 1u; l++) ahead(rec, sub, l);
      __syncthreads(); /* tok[] visible for window 0 issue */

      auto issue1 = [&](uint32_t w) {
        uint32_t* bbase = smem + (w & 1u) * M::Buf;
        uint32_t* csb = bbase;
        uint4* xsb = (uint4*)(bbase + M::Cs);
        const uint32_t k0 = w * M::KW;
        constexpr uint32_t kVecs = M::Rows * (M::KW / 8u); /* 96 * 12 = 1,152 uint4s */
        for (uint32_t u = tid; u < kVecs; u += kPfW * 32u) {
          const uint32_t r_all = u / 12u, c = u % 12u, b = r_all >> 3, r = r_all & 7u;
          const uint32_t tr = tok[r_all];
          const bool ok = tr != ~0u;
          const uint16_t* src = p.x + (uint64_t)(ok ? tr : 0u) * M::K + k0 + c * 8u;
          uint4* dst = xsb + (b * 12u + c) * 8u + (r ^ (c & 7u));
          if (((uintptr_t)p.x & 15u) == 0u) {
            cp_async16z(dst, src, ok ? 16u : 0u);
          } else {
            uint32_t* d4 = (uint32_t*)dst;
            const uint32_t* s4 = (const uint32_t*)src;
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) cp_async4z(d4 + j, s4 + j, ok ? 4u : 0u);
          }
        }
        if (live) {
          const uint8_t* codes = rec + p.off_codes + (uint64_t)tile * 16u * M::Rb + k0 / 2u;
          uint32_t* to = csb + warp * (16u * M::Grp * 4u);
          cp_async16(to + ((lane >> 4) * 16u + (lane & 15u)) * 4u, codes + (uint64_t)(lane & 15u) * M::Rb + (lane >> 4) * 16u);
          if (lane < 16u) cp_async16(to + (2u * 16u + lane) * 4u, codes + (uint64_t)lane * M::Rb + 32u);
        }
      };

      constexpr uint32_t nw = M::K / M::KW;
      issue1(0u);
      cp_commit();
      for (uint32_t w = 0; w < nw; w++) {
        cp_wait<0>();
        __syncthreads();
        if (w + 1u < nw) {
          issue1(w + 1u);
          cp_commit();
        }
        if (w == nw - 2u && ctl[0] < total) {
          const uint32_t gn = group_of(ctl[0]), en = (uint32_t)p.g_expert[gn];
          if (en < p.n_experts) ahead(p.rec + (uint64_t)en * p.stride, (ctl[0] - pre[2u * gn]) % M::Subs, 0u);
        }
        if (live) {
          const uint32_t k0 = w * M::KW;
          const uint32_t* bbase = smem + (w & 1u) * M::Buf;
          const uint4* cw = (const uint4*)(bbase + warp * (16u * M::Grp * 4u)) + r_lo;
          const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(bbase + M::Cs);
          const uint8_t* sw = ss + (warp * 16u + r_lo) * M::ScG + k0 / 32u;
          const uint32_t h = (lane >> 3) & 1u, r = lane & 7u;
#pragma unroll 1
          for (uint32_t g = 0; g < M::Grp; g++) {
            const uint4 lo = cw[g * 16u], up = cw[g * 16u + 8u];
            const float sl = pf_scale(sw[g]), sh = pf_scale(sw[8u * M::ScG + g]);
            const uint32_t q = 8u * tq;
            const uint32_t a0[4] = {pf_pair((lo.x >> q) & 255u), pf_pair((up.x >> q) & 255u), pf_pair((lo.y >> q) & 255u), pf_pair((up.y >> q) & 255u)};
            const uint32_t a1[4] = {pf_pair((lo.z >> q) & 255u), pf_pair((up.z >> q) & 255u), pf_pair((lo.w >> q) & 255u), pf_pair((up.w >> q) & 255u)};
            const uint32_t c0 = g * 4u + h;
            const uint32_t addr0 = xs_base + ((c0 * 8u + (r ^ (c0 & 7u))) << 4);
#pragma unroll
            for (int b = 0; b < (int)M::NB; b++) {
              if ((uint32_t)b >= nb_live) break;
              float c[4];
              uint32_t b0, b1;
              pf_ldmatrix_x2(b0, b1, addr0 + (uint32_t)b * 1536u);
              pf_mma_new(c, a0, b0, b1);
              pf_ldmatrix_x2(b0, b1, (addr0 + (uint32_t)b * 1536u + 256u) ^ 32u);
              pf_mma_acc(c, a1, b0, b1);
              tot[b][0] += sl * c[0];
              tot[b][1] += sl * c[1];
              tot[b][2] += sh * c[2];
              tot[b][3] += sh * c[3];
            }
          }
        }
      }
      __syncthreads(); /* epilogue reuses smem */
    } else {
      /* STAGE 2 (row-major W2 fallback when W2 is not stored by column): exact original loop with hardware pf_pair. */
      if (tid < M::Rows) {
        uint32_t at = ~0u;
        if (tid < cnt) {
          const uint32_t t = (uint32_t)p.g_token[ent0 + tid], s = (uint32_t)p.g_slot[ent0 + tid];
          if (t < p.rows && s < p.top_k) at = t * p.top_k + s;
        }
        rix[tid] = at;
      }
      __syncthreads();
#pragma unroll
      for (uint32_t l = 1; l < M::Ahead; l++) ahead(rec, sub, l);
      constexpr uint32_t nw = M::K / M::KW;
      for (uint32_t w = 0; w < nw; w++) {
        const uint32_t k0 = w * M::KW;
#pragma unroll
        for (int i = 0; i < (int)(M::Rows / kPfW); i++) {
          const uint32_t r = warp + i * kPfW, at = rix[r];
          const bool ok = at != ~0u;
          const uint32_t* xr = (const uint32_t*)(p.x + (uint64_t)(ok ? at : 0u) * M::K) + lane;
          uint32_t* dst = xs + ((r >> 3) * M::Steps * 32u + (lane >> 3) * 32u + (r & 7u) * 4u + (lane & 3u)) * 2u + ((lane >> 2) & 1u);
#pragma unroll
          for (int c = 0; c < (int)(M::KW / 64u); c++) cp_async4z(dst + c * 256, xr + k0 / 2u + c * 32, ok ? 4u : 0u);
        }
        if (live) {
          const uint8_t* codes = rec + p.off_codes + (uint64_t)tile * 16u * M::Rb + k0 / 2u;
          uint32_t* to = cs + warp * (16u * M::Grp * 4u);
#pragma unroll
          for (uint32_t i = 0; i < M::Grp / 2u; i++) {
            const uint32_t q = lane + 32u * i, row = q / M::Grp, g = q % M::Grp;
            cp_async16(to + (g * 16u + row) * 4u, codes + (uint64_t)row * M::Rb + g * 16u);
          }
          if (lane < 16u) pf_copy8(ss + (warp * 16u + lane) * M::Grp, rec + p.off_scales + ((uint64_t)tile * 16u + lane) * M::G + k0 / 32u);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        if (w + 1u < nw) {
#pragma unroll
          for (int i = 0; i < (int)(M::Rows / kPfW); i++) {
            const uint32_t at = rix[warp + i * kPfW];
            if (at != ~0u && lane < M::KW / 64u) pf_ask((const uint8_t*)(p.x + (uint64_t)at * M::K) + (k0 + M::KW) * 2u + lane * 128u);
          }
        }
        ahead(rec, sub, k0 / 256u + M::Ahead);
        if (w == nw - 2u && ctl[0] < total) {
          const uint32_t gn = group_of(ctl[0]), en = (uint32_t)p.g_expert[gn];
          if (en < p.n_experts) ahead(p.rec + (uint64_t)en * p.stride, (ctl[0] - pre[2u * gn]) % M::Subs, 0u);
        }
        if (live) {
          const unsigned long long* xs64 = (const unsigned long long*)xs;
          const uint4* cw = (const uint4*)(cs + warp * (16u * M::Grp * 4u)) + r_lo;
          const uint8_t* sw = ss + (warp * 16u + r_lo) * M::ScG;
#pragma unroll 1
          for (uint32_t g = 0; g < M::Grp; g++) {
            const uint4 lo = cw[g * 16u], up = cw[g * 16u + 8u];
            const float sl = pf_scale(sw[g]), sh = pf_scale(sw[8u * M::ScG + g]);
            const uint32_t q = 8u * tq;
            const uint32_t a0[4] = {pf_pair((lo.x >> q) & 255u), pf_pair((up.x >> q) & 255u), pf_pair((lo.y >> q) & 255u), pf_pair((up.y >> q) & 255u)};
            const uint32_t a1[4] = {pf_pair((lo.z >> q) & 255u), pf_pair((up.z >> q) & 255u), pf_pair((lo.w >> q) & 255u), pf_pair((up.w >> q) & 255u)};
            const unsigned long long* xb = xs64 + 2u * g * 32u + lane;
#pragma unroll
            for (int b = 0; b < (int)M::NB; b++) {
              if ((uint32_t)b >= nb_live) break;
              float c[4];
              unsigned long long v = xb[b * (int)(M::Steps * 32u)];
              pf_mma_new(c, a0, (uint32_t)v, (uint32_t)(v >> 32));
              v = xb[b * (int)(M::Steps * 32u) + 32];
              pf_mma_acc(c, a1, (uint32_t)v, (uint32_t)(v >> 32));
              tot[b][0] += sl * c[0];
              tot[b][1] += sl * c[1];
              tot[b][2] += sh * c[2];
              tot[b][3] += sh * c[3];
            }
          }
        }
        if ((k0 + M::KW) % M::Range == 0u) {
          const uint32_t range = k0 / M::Range;
#pragma unroll
          for (int b = 0; b < (int)M::NB; b++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const float t = (range == 0u ? 0.0f : sum[b][q]) + tot[b][q];
              if (range == 3u) {
                tot[b][q] = t;
              } else {
                sum[b][q] = t;
                tot[b][q] = 0.0f;
              }
            }
        }
        __syncthreads();
      }
    }

    /* The lane holds rows r_lo, r_lo + 8 of its tile and, per batch, routes 2tq, 2tq + 1. Then the
     * warps deal out the lines of four routes each: lane 8j + o has values 8o … 8o + 7 of the j-th. */
    const uint32_t oct = lane & 7u, jr = lane >> 3;
#pragma unroll
    for (uint32_t rd = 0; rd < M::Rows / kPfRed; rd++) {
      if (rd * kPfRed >= nb_live * 8u) break;
#pragma unroll
      for (int b = 0; b < (int)(kPfRed / 8u); b++) {
        const float* t = tot[rd * (kPfRed / 8u) + b];
        float* dst = red + (b * 8u + 2u * tq) * M::Rs + warp * 16u + r_lo;
        dst[0] = t[0];
        dst[M::Rs] = t[1];
        dst[8] = t[2];
        dst[M::Rs + 8u] = t[3];
      }
      __syncthreads();
      const uint32_t left = min(kPfRed, cnt - rd * kPfRed); /* at least 1: the last batch has a route */
      for (uint32_t i = warp; i < (left + 3u) / 4u * M::Chunks; i += kPfW) {
        const uint32_t ch = i % M::Chunks, rr = i / M::Chunks * 4u + jr;
        const uint32_t m = rd * kPfRed + rr, n = sub * M::Cols + ch * 64u + oct * 8u;
        const uint32_t row = m < cnt ? rix[m] : ~0u;
        if (row == ~0u || n >= M::N) continue;
        const uint64_t at = (uint64_t)row * M::N + n;
        const float4* src = (const float4*)(red + rr * M::Rs + ch * 64u + oct * 8u);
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
          *(uint4*)(p.h + at) = make_uint4(pack_f16(v[0], v[1]), pack_f16(v[2], v[3]), pack_f16(v[4], v[5]), pack_f16(v[6], v[7]));
        } else {
          const float wgt = p.g_weight[ent0 + m];
          float4* const y = (float4*)(p.y + at);
          y[0] = make_float4(v[0] * wgt * 4.0f, v[1] * wgt * 4.0f, v[2] * wgt * 4.0f, v[3] * wgt * 4.0f);
          y[1] = make_float4(v[4] * wgt * 4.0f, v[5] * wgt * 4.0f, v[6] * wgt * 4.0f, v[7] * wgt * 4.0f);
        }
      }
      __syncthreads();
    }
    item = ctl[0];
  }
}

template <int STAGE>
SpkStatus launch_mxfp4_gemm(SpkRt* rt, const ExpP& p) {
  using M = Pf<STAGE>;
  constexpr auto kernel = k_expert_mxfp4_gemm<STAGE>;
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPfSmemLimit));
    allowed = true;
  }
  /* One block per SM; fewer when the window has fewer items: at most a chunk a group and one per Rows routes. */
  const uint64_t worst = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / M::Rows) * M::Subs;
  const uint32_t blocks = (uint32_t)(worst < (uint64_t)rt->sm_count ? worst : (uint64_t)rt->sm_count);
  ClampP clamp;
  clamp.set(p.clamp);
  spk_launch(rt, kernel, blocks, kPfW * 32u, M::smem(p.maxg), p, clamp);
  return spk_launched(rt, STAGE == 1 ? "expert W1 mxfp4 gemm" : "expert W2 mxfp4 gemm");
}

}  // namespace

/* Records of [4096, 768], their parts and the scratch where 16 bytes move at once, and a routing record whose
 * groups fit beside the staging. */
bool spk_mxfp4_prefill_takes(const SpkExpertArgs* a) {
  const SpkWeight& w = a->experts;
  if (w.format != SPK_FMT_MXFP4 || w.n != kPfMid || w.k != kPfLat || w.stride_bytes == 0) return false;
  if (a->chunk_rows != 0 && a->chunk_rows < a->rows) return false; /* launch_experts says why */
  if (((uintptr_t)w.dev | w.stride_bytes | (uintptr_t)a->h | (uintptr_t)a->y) % 16u != 0) return false;
  const uint64_t experts = w.bytes / w.stride_bytes, routes = (uint64_t)a->rows * a->top_k, maxg = experts < routes ? experts : routes;
  return maxg <= 1024u && Pf<1>::smem((uint32_t)maxg) <= kPfSmemLimit && Pf<2>::smem((uint32_t)maxg) <= kPfSmemLimit;
}

SpkStatus spk_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs* a) {
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_MXFP4>(rt, a, "K08 mxfp4_moe", p1, p2));
  SpkStatus s = launch_mxfp4_gemm<1>(rt, p1);
  if (s == SPK_OK) s = spk_by_column(a->experts) ? spk_columns_w2(rt, a, false, true) : launch_mxfp4_gemm<2>(rt, p2);
  if (s != SPK_OK) { /* W1's queue is W2's to set back; a capture that failed never runs */
    if (!rt->capturing) (void)cudaMemsetAsync(p1.next, 0, 2u * SPK_EXPERT_NEXT_BYTES, spk_stream(rt));
    return s;
  }
  return spk_expert_reduce_launch(rt, a, p1.k);
}

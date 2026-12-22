/* p1_experts.cu — K08 over a prefill window on the block-scaled FP4 tensor core of sm_121a.
 *
 * PROTOTYPE: compiled and tested on the CPU only, never run. Not part of the build. See ../README.md.
 *
 * The operation is that of k06_experts.cu for SPK_FMT_MXFP4 (reference: sparkplug-core
 * reference/k06.rs):  h = fp16(clamped_relu2(W1 · a) / 4),  y = (W2 · h) · w · 4, then the slot
 * reduction with the latent norm, which is production's own kernel.
 *
 * Launches:
 *   k_p1_pad<W>          the Groups record padded to W lanes a group (groups.cuh)
 *   k_p1_digits<D>       `a` as E2M1 digits (mxf4.cuh)
 *   k_p1_fc<1, …>        W1 · a, the activation, and h as digits
 *   k_p1_fc<2, …>        W2 · h into y
 *   k_expert_reduce      production's
 *
 * A row does not depend on the rows it shares a tile with: its scales and digits come from its own
 * values, an MMA's column n from column n of B, and the order of the sums over K is that of the
 * record. So it has the bits it has alone, whatever the window holds (G-X1) — to be confirmed on the
 * device (../bench/bench.cu, `experts --alone`). */
#include "k06_experts.cuh"

#include "groups.cuh"
#include "p1_experts.h"

namespace {

using p1::Digits;
using p1::Tile;

/* ---- padding ------------------------------------------------------------------------------------ */

struct PadP {
  SpkGroupsView in, out;
  uint32_t maxg; /* groups the input can hold */
};

constexpr uint32_t kPadThreads = 512;

/* Shared: pre[2 · (maxg + 1)]. */
template <uint32_t W>
__global__ void __launch_bounds__(kPadThreads) k_p1_pad(PadP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t pre[];
  const uint32_t tid = threadIdx.x;
  const uint32_t size = min((uint32_t)max(p.in.size[0], 0), p.maxg);
  if (tid == 0) p1::pad_prefix(p.in.count, size, p.in.slots, W, pre);
  __syncthreads();
  const uint32_t groups = pre[2u * size];
  if (blockIdx.x == 0 && tid == 0) p.out.size[0] = (int32_t)groups;
  for (uint32_t i = blockIdx.x * kPadThreads + tid; i < groups * W; i += gridDim.x * kPadThreads) {
    const uint32_t g = i / W, l = i % W;
    const p1::PadLane at = p1::pad_lane(pre, size, W, g, l);
    if (l == 0) {
      p.out.expert[g] = p.in.expert[at.from];
      p.out.count[g] = (int32_t)at.count;
    }
    p.out.token[i] = at.live ? p.in.token[at.entry] : -1;
    p.out.slot[i] = at.live ? p.in.slot[at.entry] : -1;
    p.out.weight[i] = at.live ? p.in.weight[at.entry] : 0.0f;
  }
}

/* ---- activations as digits ------------------------------------------------------------------------ */

/* A warp's 32 values, one block of columns, into its digits (16 · D bytes at q) and its scale byte. */
template <uint32_t D>
__device__ __forceinline__ void put_digits(float x, uint32_t lane, uint8_t* q, uint8_t* e) {
  uint32_t top = __float_as_uint(x) & 0x7FFFFFFFu; /* as integers magnitudes compare like floats, NaN above all */
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
  const uint32_t s = Digits<D>::scale(top), c = Digits<D>::codes(Digits<D>::grid(x, s));
  uint32_t w[D];
#pragma unroll
  for (uint32_t d = 0; d < D; d++) {
    w[d] = Digits<D>::word(c, d, lane);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) w[d] |= __shfl_xor_sync(0xFFFFFFFFu, w[d], o);
  }
  /* Every lane of an octet has its D words; lane d of the octet stores digit d's. */
  const uint32_t i = lane & 7u;
  uint32_t v = w[0];
#pragma unroll
  for (uint32_t d = 1; d < D; d++) v = i == d ? w[d] : v;
  if (i < D) ((uint32_t*)q)[4u * i + (lane >> 3)] = v;
  if (lane == 0) *e = (uint8_t)s;
}

struct DigP {
  const uint16_t* x; /* FP16 [rows, k] */
  uint8_t* q;
  uint8_t* e;
  uint32_t rows, k;
};

template <uint32_t D>
__global__ void __launch_bounds__(256) k_p1_digits(DigP p) {
  spk_pdl_entry();
  const uint32_t lane = threadIdx.x & 31u, blocks = p.k / p1::kBlock;
  const uint64_t unit = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5);
  if (unit >= (uint64_t)p.rows * blocks) return;
  const float x = f16_to_f32(p.x[unit * p1::kBlock + lane]);
  const uint64_t row = unit / blocks;
  const uint32_t b = (uint32_t)(unit % blocks);
  put_digits<D>(x, lane, p.q + row * p1::digit_row_bytes<D>(p.k) + p1::digit_at<D>(b, 0), p.e + unit);
}

/* ---- the GEMM ------------------------------------------------------------------------------------- */

struct FcP {
  const uint8_t* rec; /* expert records */
  uint64_t stride, off_codes, off_scales;
  const uint8_t* q; /* the input rows as digits, and their scales: `a` per token (W1), `h` per slot (W2) */
  const uint8_t* e;
  const int32_t* g_size; /* the padded record */
  const int32_t* g_expert;
  const int32_t* g_count;
  const int32_t* g_token;
  const int32_t* g_slot;
  const float* g_weight;
  uint8_t* hq; /* W1: h as digits, and its scales */
  uint8_t* he;
  float* y; /* f32 [rows · top_k, k_lat] */
  float clamp;
  uint32_t n, k; /* this stage's matrix */
  uint32_t k_lat, rows, top_k, n_experts, limit;
};

/* Shared memory a block may have when OCC of them are to share an SM: 102,400 bytes, of which the
 * device keeps 1,024 per block (CUDA_KERNELS.md §1: one block may take 101,376). */
constexpr uint32_t smem_budget(uint32_t occ) { return 102400u / occ - 1024u; }

template <uint32_t D, uint32_t WM, uint32_t WN, uint32_t TK, uint32_t NST, uint32_t OCC>
struct Cut {
  using T = Tile<16u * WM, 16u * WN, TK, D>;
  static constexpr uint32_t kThreads = WM * WN * 32u;
  static constexpr uint32_t kSmem = NST * T::kBytes + 3u * 4u * T::N; /* stages | lanes[3][N] */
  static_assert(NST == 1u || NST == 2u, "windows in flight");
  static_assert(kSmem <= smem_budget(OCC), "the stages do not fit the blocks an SM is to hold");
  static_assert(4u * T::M * T::N <= NST * T::kBytes, "the epilogue's M × N results reuse the stages");
};

/* A stage of an expert over the lanes of one padded group: M rows of the weight × N lanes a block.
 *
 * Warp (wm, wn) owns rows 16 wm … + 15 and lanes 16 wn … + 15, two MMAs of 8 columns per 64 columns of
 * K and digit. K runs in windows of TK columns, NST of them in shared memory. Codes, digits and
 * scales are copied there by cp.async as they are stored; ldmatrix hands them to the lanes, and they
 * go into the MMA unchanged. A lane loads a window's scales once (mxf4.cuh, "scales").
 *
 * Items are (group, tile of M rows), taken in that order by a persistent grid: blocks that run at the
 * same time read the same activations, and the next group of an expert finds its weights in L2. */
template <int STAGE, uint32_t D, uint32_t WM, uint32_t WN, uint32_t TK, uint32_t NST, uint32_t OCC>
__global__ void __launch_bounds__(WM* WN * 32u, OCC) k_p1_fc(FcP p) {
  using X = Cut<D, WM, WN, TK, NST, OCC>;
  using T = typename X::T;
  constexpr uint32_t M = T::M, N = T::N, THREADS = X::kThreads;
  spk_pdl_entry();
  extern __shared__ uint8_t sm[];
  float* red = (float*)sm; /* [N][M], after the last window */
  uint32_t* lanes = (uint32_t*)(sm + NST * T::kBytes); /* input row | slot of h and y | weight */
  constexpr uint32_t kDead = 0xFFFFFFFFu;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, wm = warp % WM, wn = warp / WM;
  const uint32_t groups = min((uint32_t)max(p.g_size[0], 0), p.limit), tiles = p.n / M, blocks = p.k / p1::kBlock;

  if (STAGE == 1) { /* every slot is absent until W2 writes it (k06_experts.cu) */
    for (uint32_t i = blockIdx.x * THREADS + tid; i < p.rows * p.top_k; i += gridDim.x * THREADS) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }

  for (uint64_t item = blockIdx.x; item < (uint64_t)groups * tiles; item += gridDim.x) {
    const uint32_t g = (uint32_t)(item / tiles), m0 = (uint32_t)(item % tiles) * M;
    const uint32_t ex = (uint32_t)p.g_expert[g], live = min((uint32_t)max(p.g_count[g], 0), N);
    if (ex >= p.n_experts) continue;
    if (tid < N) {
      const uint32_t at = g * N + tid;
      const uint32_t t = (uint32_t)p.g_token[at], s = (uint32_t)p.g_slot[at];
      const bool ok = tid < live && t < p.rows && s < p.top_k;
      lanes[tid] = ok ? (STAGE == 1 ? t : t * p.top_k + s) : kDead;
      lanes[N + tid] = ok ? t * p.top_k + s : kDead;
      ((float*)lanes)[2u * N + tid] = p.g_weight[at];
    }
    __syncthreads();
    const uint8_t* rec = p.rec + (uint64_t)ex * p.stride;
    const uint8_t* codes = rec + p.off_codes + (uint64_t)m0 * (p.k / 2u);
    const uint8_t* scales = rec + p.off_scales + (uint64_t)m0 * blocks;

    /* Window w into its stage, codes and digits in pieces of 16 bytes: with windows of 256 or 512
     * columns a warp's 32 pieces are whole lines. */
    constexpr uint32_t SB = T::H % 8u ? 4u : 8u; /* bytes of scales a piece */
    auto copy_scales = [](void* dst, const void* src) {
      if constexpr (SB == 8u) {
        p1::cp_async8(dst, src);
      } else {
        cp_async4(dst, src);
      }
    };
    auto issue = [&](uint32_t w) {
      uint8_t* st = sm + (w % NST) * T::kBytes;
      const uint32_t h0 = w * T::H, hs = min(T::H, blocks - h0);
      for (uint32_t u = tid; u < M * hs; u += THREADS) {
        const uint32_t row = u / hs, h = u % hs;
        cp_async16(st + T::a(h, row), codes + (uint64_t)row * (p.k / 2u) + (h0 + h) * 16u);
      }
      for (uint32_t u = tid; u < M * (hs / SB); u += THREADS) {
        const uint32_t row = u / (hs / SB), c = u % (hs / SB) * SB;
        copy_scales(st + T::sa(row, c / 4u), scales + (uint64_t)row * blocks + h0 + c);
      }
      for (uint32_t u = tid; u < N * hs * D; u += THREADS) {
        const uint32_t l = u / (hs * D), v = u % (hs * D), r = lanes[l];
        if (r != kDead) cp_async16(st + T::b(v / D, v % D, l), p.q + (uint64_t)r * p1::digit_row_bytes<D>(p.k) + p1::digit_at<D>(h0, v));
      }
      for (uint32_t u = tid; u < N * (hs / SB); u += THREADS) {
        const uint32_t l = u / (hs / SB), c = u % (hs / SB) * SB, r = lanes[l];
        if (r != kDead) copy_scales(st + T::sb(l, c / 4u), p.e + (uint64_t)r * blocks + h0 + c);
      }
    };

    float c[2][4];
#pragma unroll
    for (uint32_t b = 0; b < 2u; b++)
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) c[b][j] = 0.0f;
    const bool busy = 16u * wn < live, both = 16u * wn + 8u < live; /* dead lanes come last */

    const uint32_t nw = (p.k + TK - 1u) / TK;
    if (NST == 2u) {
      issue(0);
      cp_commit();
    }
    for (uint32_t w = 0; w < nw; w++) {
      if (NST == 1u) {
        issue(w);
        cp_commit();
      }
      cp_wait<0>(); /* window w is in, and (two stages) every warp is done with w − 1, which w + 1 replaces */
      __syncthreads();
      if (NST == 2u) {
        if (w + 1u < nw) issue(w + 1u);
        cp_commit();
      }
      if (busy) {
        const uint8_t* st = sm + (w % NST) * T::kBytes;
        const uint32_t steps = min(TK, p.k - w * TK) / p1::kK;
        constexpr uint32_t QA = (TK + 255u) / 256u; /* at 384 columns half of the second words are not selected */
        uint32_t sa[QA], sb[2];
#pragma unroll
        for (uint32_t q = 0; q < QA; q++) {
          const p1::At at = p1::sa_word(lane, q);
          sa[q] = *(const uint32_t*)(st + T::sa(16u * wm + at.r, at.c));
        }
#pragma unroll
        for (uint32_t b = 0; b < 2u; b++) {
          const p1::At at = p1::sb_word(lane, T::H / 4u);
          sb[b] = *(const uint32_t*)(st + T::sb(16u * wn + 8u * b + at.r, at.c));
        }
        p1::each<0u, TK / p1::kK>([&](auto step) {
          constexpr uint32_t S = decltype(step)::value;
          if (S < steps) {
            uint32_t a[4];
            p1::ldmatrix_x4(a, st + T::a_addr(lane, wm, S));
#pragma unroll
            for (uint32_t d = 0; d < D; d++) {
              uint32_t b[4];
              p1::ldmatrix_x4(b, st + T::b_addr(lane, wn, S, d));
              p1::mma_mxf4<S>(c[0], a, b, sa[p1::a_reg(S)], Digits<D>::scales(sb[0], d));
              if (both) p1::mma_mxf4<S>(c[1], a, b + 2, sa[p1::a_reg(S)], Digits<D>::scales(sb[1], d));
            }
          }
        });
      }
      if (NST == 1u) __syncthreads();
    }
    if (NST == 2u) __syncthreads();

    if (busy) {
#pragma unroll
      for (uint32_t b = 0; b < 2u; b++) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
          const p1::At at = p1::c_at(lane, j);
          red[(16u * wn + 8u * b + at.c) * M + 16u * wm + at.r] = c[b][j];
        }
      }
    }
    __syncthreads();
    if (STAGE == 1) {
      /* A warp takes 32 rows of a lane: a block of h's columns under one scale. */
      for (uint32_t u = warp; u < live * (M / 32u); u += WM * WN) {
        const uint32_t l = u / (M / 32u), b = u % (M / 32u), at = lanes[N + l];
        if (at == kDead) continue;
        const float v = clamped_relu2_f32(red[l * M + b * 32u + lane], p.clamp) * 0.25f;
        put_digits<D>(f16_to_f32(f32_to_f16(v)), lane, p.hq + (uint64_t)at * p1::digit_row_bytes<D>(p.n) + p1::digit_at<D>(m0 / 32u + b, 0),
                      p.he + (uint64_t)at * (p.n / 32u) + m0 / 32u + b);
      }
    } else {
      for (uint32_t u = tid; u < live * M; u += THREADS) {
        const uint32_t l = u / M, at = lanes[N + l];
        if (at != kDead) p.y[(uint64_t)at * p.k_lat + m0 + u % M] = red[u] * ((const float*)lanes)[2u * N + l] * 4.0f;
      }
    }
    __syncthreads();
  }
}

/* ---- launches --------------------------------------------------------------------------------------- */

template <int STAGE, uint32_t D, uint32_t WM, uint32_t WN, uint32_t TK, uint32_t NST, uint32_t OCC>
SpkStatus launch_fc(SpkRt* rt, const FcP& p) {
  using X = Cut<D, WM, WN, TK, NST, OCC>;
  constexpr auto kernel = k_p1_fc<STAGE, D, WM, WN, TK, NST, OCC>;
  SPK_REQUIRE(rt, p.n % X::T::M == 0 && p.k % 256u == 0, "P1: matrix [%u, %u] is not whole tiles of %u rows, or its K not a multiple of 256", p.n, p.k, X::T::M);
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)X::kSmem));
    allowed = true;
  }
  const uint64_t worst = (uint64_t)p.limit * (p.n / X::T::M), cap = (uint64_t)rt->sm_count * OCC;
  spk_launch(rt, kernel, (uint32_t)(worst < cap ? worst : cap), X::kThreads, X::kSmem, p);
  return spk_launched(rt, STAGE == 1 ? "P1 expert W1" : "P1 expert W2");
}

template <uint32_t W>
SpkStatus launch_pad(SpkRt* rt, const PadP& p) {
  const uint32_t blocks = min((uint32_t)rt->sm_count, (p.out.limit * W + kPadThreads - 1u) / kPadThreads);
  spk_launch(rt, k_p1_pad<W>, blocks, kPadThreads, 8u * (p.maxg + 1u), p);
  return spk_launched(rt, "P1 pad");
}

template <uint32_t D>
SpkStatus launch_all(SpkRt* rt, const DigP& dig, const FcP& w1, const FcP& w2, uint32_t profile) {
  spk_launch(rt, k_p1_digits<D>, (uint32_t)(((uint64_t)dig.rows * (dig.k / p1::kBlock) + 7u) / 8u), 256, 0, dig);
  SPK_TRY(spk_launched(rt, "P1 digits"));
  switch (profile) {
    case SPK_P1_SM121:
      SPK_TRY((launch_fc<1, D, 8, 1, D == 4u ? 384 : 512, 1, 2>(rt, w1)));
      return launch_fc<2, D, 8, 1, D == 4u ? 384 : 512, 1, 2>(rt, w2);
    case SPK_P1_WIDE:
      SPK_TRY((launch_fc<1, D, 8, 2, 256, 2, 1>(rt, w1)));
      return launch_fc<2, D, 8, 2, 256, 2, 1>(rt, w2);
    case SPK_P1_TALL: /* W1 is not whole tiles of 384 rows */
      SPK_TRY((launch_fc<1, D, 16, 1, 256, 2, 1>(rt, w1)));
      return launch_fc<2, D, 24, 1, 256, 1, 1>(rt, w2);
  }
  return spk_fail(rt, SPK_E_UNSUPPORTED, "P1: profile %u", profile);
}

}  // namespace

extern "C" SpkStatus spk_p1_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs* a, const SpkP1Scratch* s) {
  SPK_ARGS(rt, a, "P1");
  SPK_REQUIRE(rt, s && s->groups && s->a_codes && s->a_scales && s->h_codes && s->h_scales, "P1: null scratch");
  SPK_REQUIRE(rt, s->digits >= 1u && s->digits <= 4u, "P1: %u digits", s->digits);
  ExpP w1, w2; /* production's checks of the arguments, and where the matrices are */
  SPK_TRY(expert_stages<X_MXFP4>(rt, a, "P1 mxfp4_prefill", w1, w2));
  /* What cp.async needs: codes and digits in pieces of 16 bytes, scales in pieces of 8. */
  if ((((uintptr_t)w1.rec | w1.stride | w1.off_codes | w2.off_codes | (uintptr_t)s->a_codes | (uintptr_t)s->h_codes) & 15u) ||
      ((w1.off_scales | w2.off_scales | (uintptr_t)s->a_scales | (uintptr_t)s->h_scales) & 7u))
    return spk_fail(rt, SPK_E_UNSUPPORTED, "P1: records or scratch are not aligned for cp.async");

  const uint32_t n_experts = w1.n_experts, width = s->profile == SPK_P1_WIDE ? 32u : 16u;
  PadP pad;
  pad.in = spk_groups_view(a->groups, n_experts, a->rows, a->top_k);
  pad.out = spk_groups_view(s->groups, n_experts, a->rows, a->top_k);
  pad.maxg = w1.maxg;
  SPK_TRY(width == 32u ? launch_pad<32>(rt, pad) : launch_pad<16>(rt, pad));

  FcP f1 = {}, f2;
  f1.rec = w1.rec, f1.stride = w1.stride, f1.off_codes = w1.off_codes, f1.off_scales = w1.off_scales;
  f1.q = (const uint8_t*)s->a_codes, f1.e = (const uint8_t*)s->a_scales;
  f1.g_size = pad.out.size, f1.g_expert = pad.out.expert, f1.g_count = pad.out.count;
  f1.g_token = pad.out.token, f1.g_slot = pad.out.slot, f1.g_weight = pad.out.weight;
  f1.hq = (uint8_t*)s->h_codes, f1.he = (uint8_t*)s->h_scales, f1.y = w1.y, f1.clamp = w1.clamp;
  f1.n = w1.n, f1.k = w1.k, f1.k_lat = w1.k_lat, f1.rows = a->rows, f1.top_k = a->top_k;
  f1.n_experts = n_experts, f1.limit = pad.out.limit;
  f2 = f1;
  f2.off_codes = w2.off_codes, f2.off_scales = w2.off_scales, f2.n = w2.n, f2.k = w2.k;
  f2.q = f1.hq, f2.e = f1.he;
  const DigP dig = {(const uint16_t*)a->a, (uint8_t*)s->a_codes, (uint8_t*)s->a_scales, a->rows, w1.k};
  switch (s->digits) {
    case 1: SPK_TRY(launch_all<1>(rt, dig, f1, f2, s->profile)); break;
    case 2: SPK_TRY(launch_all<2>(rt, dig, f1, f2, s->profile)); break;
    case 3: SPK_TRY(launch_all<3>(rt, dig, f1, f2, s->profile)); break;
    default: SPK_TRY(launch_all<4>(rt, dig, f1, f2, s->profile)); break;
  }
  return spk_expert_reduce_launch(rt, a, w1.k);
}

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
 * W25 with one token in the window (decode at c1) takes `k_expert_line` instead: there every lane
 * of the template above reads one word of a different row per MMA, and the memory system charges
 * per request (M1_NOTES.md §5.2). The line kernel reads each code line once, as one coalesced
 * load, and no code moves between lanes — see its comment for how the tensor core is used.
 */
#include "common.cuh"

namespace {

enum { X_W25 = 0, X_MXFP4 = 1 };

constexpr uint32_t kAbsent = 0x7FC5A17Eu; /* a NaN payload no computation produces */

struct ExpP {
  const uint8_t* rec;      /* expert records */
  uint64_t stride;         /* bytes per record */
  uint64_t off_codes, off_scales; /* this stage's matrix inside a record */
  const uint16_t* x;       /* FP16 input rows: a [rows, K] (W1) or h [rows·top_k, K] (W2) */
  /* The Groups record's arrays, resolved by the launcher (see the note on spk_groups_view). */
  const int32_t* g_size;
  const int32_t* g_expert;
  const int32_t* g_count;
  const int32_t* g_token;
  const int32_t* g_slot;
  const float* g_weight;
  uint16_t* h;             /* FP16 [rows·top_k, n_mid] */
  float* y;                /* f32 [rows·top_k, k_lat] */
  uint64_t wht_mask;
  float clamp;
  uint32_t n, k;           /* this stage's matrix: output rows, input columns */
  uint32_t k_lat;          /* row length of y */
  uint32_t rows, top_k;
  uint32_t slots;          /* capacity of the record's route arrays */
  uint32_t n_experts, maxg;
};

__device__ __forceinline__ uint32_t w25_pair(uint32_t two_codes) { return __byte_perm(0xB73FBE0Bu, 0x3E0B373Fu, two_codes * 0x22u + 0x1010u); }

__device__ __forceinline__ float e2m1_value(uint32_t c) {
  const uint32_t m = c & 7u;
  const float v = m < 4u ? 0.5f * (float)m : (m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f);
  return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float e8m0_value(uint32_t e) { return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? e << 23 : 0x00400000u); }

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

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

/* W25, one token: a stage of an expert as whole lines.
 *
 * A code line is 32 words; a word is 16 two-bit codes of one row, and four consecutive words are
 * one 64-column scale group, so a line is eight groups ("quads") in row-major order and lanes
 * 4q … 4q+3 hold quad q. A lane keeps its own word. In `mma.m16n8k16` a lane supplies elements of
 * A row lane/4 and of B column lane/4, at the same four K positions; with the lane's codes as A
 * (through the FP16 codebook) and the activations of the same columns as B, element (q, q) of the
 * result is Σ code · x over the columns the four lanes of quad q presented. Four MMAs walk the 16
 * codes of every word, and the diagonal — lane 4q + q/2, component q mod 2 — holds the eight group
 * sums of the line. The off-diagonal products (codes of one group against activations of another)
 * and A rows 8–15 are computed and ignored.
 *
 * Activations are staged once per item as xs[v][w] = x32[8w + v] (the FP16 pair of columns
 * 16w + 2v, 16w + 2v + 1), so the B loads of a warp hit 32 banks. Scales are consumed in the same
 * row-major order as quads: one scale line per eight code lines, fetched from the lane that holds
 * it by one shuffle. A diagonal lane adds its group sums per row (a line touches at most two rows,
 * since a row has at least eight groups) and a warp reduction closes each row into rs[row].
 *
 * STAGE 1: an item is one 64-row rotation block of W1 (a warp takes 16 rows), then
 * `clamped_relu2 · 0.25` and the rotation. STAGE 2: an item is 16 rows of W2 (a warp takes 4).
 * A persistent grid pulls (route, item) pairs. Shared, 4-byte words:
 * xs[8][k/16] | rs[OUT] | red[OUT] | pre[2·(maxg + 1)].
 *
 * The launcher checks what this relies on: records, their four parts and the tensor itself are
 * line-aligned, a row has at least eight groups, and a warp's rows end on a scale line. */
template <int STAGE>
__global__ void __launch_bounds__(128) k_expert_line(ExpP p) {
  extern __shared__ uint32_t smem[];
  constexpr uint32_t RW = STAGE == 1 ? 16u : 4u, OUT = 4u * RW;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t G = p.k / 64u, kw = p.k / 16u;
  uint32_t* xs = smem;
  float* rs = (float*)(xs + 8u * kw);
  float* red = rs + OUT;
  uint32_t* pre = (uint32_t*)(red + OUT);
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  const uint32_t subs = p.n / OUT;

  if (tid == 0) {
    /* Items and entries before each group; every route is `subs` items. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += c * subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
  }
  if (STAGE == 1 && blockIdx.x == 0) {
    for (uint32_t i = tid; i < p.rows * p.top_k; i += 128u) ((uint32_t*)p.y)[(uint64_t)i * p.k_lat] = kAbsent;
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  const uint32_t q = lane >> 2, tq = lane & 3u;
  const bool diag = tq == (q >> 1);
  const uint32_t nl = RW * p.k / 512u; /* code lines of a warp's RW rows */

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
    const uint32_t local = item - pre[2u * gi], sub = local % subs;
    const uint32_t ent = pre[2u * gi + 1u] + local / subs;
    const uint32_t e = (uint32_t)p.g_expert[gi];
    const uint32_t t = (uint32_t)p.g_token[ent], s = (uint32_t)p.g_slot[ent];
    if (e >= p.n_experts || t >= p.rows || s >= p.top_k) continue;
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
    const uint64_t slot = (uint64_t)t * p.top_k + s;
    const uint32_t* x32 = (const uint32_t*)(p.x + (STAGE == 1 ? (uint64_t)t : slot) * p.k);
    for (uint32_t i = tid; i < p.k / 2u; i += 128u) xs[(i & 7u) * kw + (i >> 3)] = x32[i];
    __syncthreads();

    const uint32_t r_a = sub * OUT + warp * RW;
    const uint32_t* cl = (const uint32_t*)(rec + p.off_codes + (uint64_t)r_a * (p.k / 4u));
    const uint32_t* sl = (const uint32_t*)(rec + p.off_scales + (uint64_t)r_a * G * 2u);
    float* mine = rs + warp * RW;
    uint32_t sreg = 0u, g0 = 0u, row0 = 0u; /* the line's first quad is group g0 of row r_a + row0 */
    float acc0 = 0.0f, acc1 = 0.0f;         /* the lane's share of rows row0 and row0 + 1 */
    for (uint32_t li = 0; li < nl; li++) {
      if ((li & 7u) == 0u) sreg = sl[(li >> 3) * 32u + lane];
      const uint32_t w = cl[li * 32u + lane];
      uint32_t gq = g0 + q, rq = row0;
      if (gq >= G) {
        gq -= G;
        rq++;
      }
      const uint32_t wr = gq * 4u + tq; /* the word's place in its row: columns 16·wr … 16·wr + 15 */
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (uint32_t u = 0; u < 4u; u++) {
        const uint32_t sh = w >> (2u * u);
        const uint32_t a[4] = {w25_pair(sh & 0x0303u), 0u, w25_pair((sh >> 16) & 0x0303u), 0u};
        const uint32_t b[2] = {xs[u * kw + wr], xs[(4u + u) * kw + wr]};
        mma_m16n8k16(c, a, b);
      }
      const uint32_t sw = __shfl_sync(0xFFFFFFFFu, sreg, 4u * (li & 7u) + (q >> 1));
      const float sc = f16_to_f32((uint16_t)((q & 1u) ? sw >> 16 : sw));
      const float v = diag ? sc * ((q & 1u) ? c[1] : c[0]) : 0.0f;
      if (rq == row0) {
        acc0 += v;
      } else {
        acc1 += v;
      }
      g0 += 8u;
      if (g0 >= G) { /* row0 is complete: the warp's sum, then the next row takes its place */
        const float sum = warp_sum(acc0);
        if (lane == 0) mine[row0] = sum;
        acc0 = acc1;
        acc1 = 0.0f;
        g0 -= G;
        row0++;
      }
    }
    __syncthreads();
    if (STAGE == 1) {
      if (tid < OUT) red[tid] = clamped_relu2_f32(rs[tid], p.clamp) * 0.25f;
      __syncthreads();
      if (tid < OUT) {
        /* numerics::wht64_rotate: H(sign ⊙ v) / 8 over the block's 64 rows. */
        float acc = 0.0f;
        for (uint32_t i = 0; i < 64u; i++) {
          const uint32_t neg = (uint32_t)((p.wht_mask >> i) & 1ull) ^ (uint32_t)(__popc(i & tid) & 1);
          acc += neg ? -red[i] : red[i];
        }
        p.h[slot * p.n + sub * OUT + tid] = f32_to_f16(acc * 0.125f);
      }
    } else if (tid < OUT) {
      p.y[slot * p.n + sub * OUT + tid] = rs[tid] * p.g_weight[ent] * 4.0f;
    }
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
  k_expert<FMT, STAGE, NB><<<blocks, 128, smem, rt->stream>>>(p);
  return spk_launched(rt, STAGE == 1 ? "expert W1" : "expert W2");
}

template <int STAGE>
SpkStatus launch_line(SpkRt* rt, const ExpP& p) {
  constexpr uint32_t OUT = STAGE == 1 ? 64u : 16u;
  const uint64_t worst = (uint64_t)p.rows * p.top_k * (p.n / OUT);
  const uint32_t smem = 4u * (p.k / 2u + 2u * OUT + 2u * (p.maxg + 1u));
  /* One item per block when the device holds them: an SM of the GB10 takes twelve 128-thread
   * blocks of this kernel (1,536 threads at 42 registers) as far as 100 KB of shared memory go. */
  const uint32_t by_smem = 100u * 1024u / (smem + 1024u);
  const uint32_t cap = (uint32_t)rt->sm_count * (by_smem < 12u ? (by_smem > 0u ? by_smem : 1u) : 12u);
  const uint32_t blocks = (uint32_t)(worst < cap ? worst : cap);
  k_expert_line<STAGE><<<blocks, 128, smem, rt->stream>>>(p);
  return spk_launched(rt, STAGE == 1 ? "expert W1 lines" : "expert W2 lines");
}

/* What `k_expert_line` relies on, for W1 [nm, kl] (a warp takes 16 rows) and W2 [kl, nm] (4 rows). */
static bool w25_lines_fit(uintptr_t dev, uint64_t record, const uint64_t* so, uint32_t nm, uint32_t kl) {
  if ((dev | record | so[1] | so[2] | so[3]) & 127u) return false;
  const uint32_t g1 = kl / 64u, g2 = nm / 64u;
  return g1 >= 8u && g1 % 4u == 0 && g2 >= 8u && g2 % 16u == 0 && nm <= 16384u && kl <= 16384u;
}

template <int FMT>
SpkStatus launch_experts(SpkRt* rt, const SpkExpertArgs* a, const char* what) {
  const SpkWeight& w = a->experts;
  const uint32_t nm = w.n, kl = w.k;
  SPK_REQUIRE(rt, w.format == (FMT == X_W25 ? (uint32_t)SPK_FMT_W25Q2 : (uint32_t)SPK_FMT_MXFP4), "%s: expert format %u", what, w.format);
  SPK_REQUIRE(rt, w.dev && a->a && a->groups && a->rows > 0 && a->top_k > 0 && a->top_k <= 32u, "%s: null experts, input or groups, or an empty window", what);
  const uint32_t grp = FMT == X_W25 ? 64u : 32u;
  SPK_REQUIRE(rt, nm > 0 && kl > 0 && nm % grp == 0 && kl % grp == 0, "%s: expert geometry [%u, %u] is not a multiple of %u", what, nm, kl, grp);
  uint64_t so[4], record;
  if (FMT == X_W25) {
    const uint64_t w1 = (uint64_t)nm * kl / 4u, s1 = (uint64_t)nm * (kl / 64u) * 2u, s2 = (uint64_t)kl * (nm / 64u) * 2u;
    so[0] = 0, so[1] = w1, so[2] = w1 + s1, so[3] = w1 + s1 + w1, record = w1 + s1 + w1 + s2;
  } else {
    const uint64_t w1 = (uint64_t)nm * kl / 2u, s1 = (uint64_t)nm * (kl / 32u), s2 = (uint64_t)kl * (nm / 32u);
    so[0] = 0, so[1] = w1, so[2] = w1 + s1, so[3] = w1 + s1 + w1, record = w1 + s1 + w1 + s2;
  }
  SPK_REQUIRE(rt, w.stride_bytes == record && w.bytes % record == 0, "%s: expert record size does not match the geometry", what);
  if (((uintptr_t)w.dev | record | so[1] | so[2] | so[3]) & 3u) return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: expert records are not 4-byte aligned", what);
  SPK_REQUIRE(rt, a->h && a->y, "%s: the CUDA expert kernels need the h and y scratch buffers", what);
  const bool norm = (a->flags & 1u) == 0;
  SPK_REQUIRE(rt, !norm || (a->out && a->latent_norm_weight), "%s: null output or norm weight", what);
  SPK_REQUIRE(rt, kl <= 8192u, "%s: latent width %u exceeds the reduction's shared memory", what, kl);

  ExpP p;
  p.rec = (const uint8_t*)w.dev;
  p.stride = record;
  const SpkGroupsView gv = spk_groups_view(a->groups, (uint32_t)(w.bytes / record), a->rows, a->top_k);
  p.g_size = gv.size;
  p.g_expert = gv.expert;
  p.g_count = gv.count;
  p.g_token = gv.token;
  p.g_slot = gv.slot;
  p.g_weight = gv.weight;
  p.slots = gv.slots;
  p.h = (uint16_t*)a->h;
  p.y = (float*)a->y;
  p.wht_mask = w.aux;
  p.clamp = a->clamp == 0.0f ? 16.0f : a->clamp;
  p.k_lat = kl;
  p.rows = a->rows;
  p.top_k = a->top_k;
  p.n_experts = (uint32_t)(w.bytes / record);
  p.maxg = p.n_experts < a->rows * a->top_k ? p.n_experts : a->rows * a->top_k;

  ExpP p1 = p, p2 = p;
  p1.n = nm, p1.k = kl, p1.off_codes = so[0], p1.off_scales = so[1], p1.x = (const uint16_t*)a->a;
  p2.n = kl, p2.k = nm, p2.off_codes = so[2], p2.off_scales = so[3], p2.x = (const uint16_t*)a->h;
  if (FMT == X_W25 && a->rows == 1u && w25_lines_fit((uintptr_t)w.dev, record, so, nm, kl)) {
    SPK_TRY(launch_line<1>(rt, p1));
    SPK_TRY(launch_line<2>(rt, p2));
  } else if (a->rows <= 8u) {
    SPK_TRY((launch_stage<FMT, 1, 1>(rt, p1, what)));
    SPK_TRY((launch_stage<FMT, 2, 1>(rt, p2, what)));
  } else {
    SPK_TRY((launch_stage<FMT, 1, 4>(rt, p1, what)));
    SPK_TRY((launch_stage<FMT, 2, 4>(rt, p2, what)));
  }
  return spk_expert_reduce_launch(rt, a, kl);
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
  k_expert_reduce<<<a->rows, 256, 4u * (k_lat + 8u), rt->stream>>>(r);
  return spk_launched(rt, "expert reduce_norm");
}

extern "C" SpkStatus spk_k_w25_decode(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K06");
  return launch_experts<X_W25>(rt, a, "K06 w25_decode");
}

extern "C" SpkStatus spk_k_w25_prefill(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K07");
  return launch_experts<X_W25>(rt, a, "K07 w25_prefill");
}

extern "C" SpkStatus spk_k_mxfp4_moe(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K08");
  return launch_experts<X_MXFP4>(rt, a, "K08 mxfp4_moe");
}

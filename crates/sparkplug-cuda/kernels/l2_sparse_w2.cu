/* L2 spk_m2_mxfp4_w2_sparse — the second stage of the MXFP4 experts read from the sparse-W2 copy
 * (sparkplug_m2.h, L2; ROADMAP.md §5 item 8). The definition is src/levers/l2_sparse_w2.rs
 * (`sparse_w2`); the copy's layout (SPK_M2_FMT_MXFP4_W2T) is described there and in the header.
 *
 * Two launches:
 *
 *   k_w2_sparse      grid (rows·top_k, ceil(k_lat / 256)), 512 threads, 4·n_mid + 32 KiB of
 *                    dynamic shared memory (48 KiB at n_mid = 4096, so no opt-in). Block (q, c)
 *                    is entry q of the Groups record (its route) and slot q of the window, on
 *                    latent columns [256c, 256c + 256).
 *   k_expert_reduce  K08's own slot reduction and latent RMSNorm (k06_experts.cu, through
 *                    spk_expert_reduce_launch), unless flags bit 0.
 *
 * A block of k_w2_sparse:
 *
 *   1. Warp 0 scans the record's counts (32 groups per step, a shuffle prefix sum) for the number
 *      of entries and the group of entry q. Entries at or past rows·top_k are not looked at: a
 *      well-formed record has no more (the CPU definition rejects one that does).
 *   2. Slot q: if no entry routes to it, the block writes its columns of y as zeros. Every slot of
 *      y is therefore written by exactly one block, routed or not.
 *   3. Route q, if it exists: the active mid rows of its h (FP16 bits other than ±0) are compacted
 *      in increasing order into shared memory, `row << 16 | h bits`, the 16 warps each taking a
 *      contiguous range of 32-row steps (ballot counts, then ballot ranks).
 *   4. Rounds of 32 active rows. Each warp loads two rows of a round: lane l takes columns
 *      8l … 8l + 7 of the tile — one u32 of codes (the tile's row is one 128-byte line) and one u64
 *      of E8M0 scales from the row's scale group — and writes their eight products W2ᵀ[i, j] · h[i]
 *      to shared memory. Loads run four rounds ahead in registers. Threads 0–255 then each add the
 *      round's 32 products of their column in increasing row order into one FP32 accumulator.
 *   5. y[slot, j] = (acc · weight) · 4.
 *
 * Numerics. Per term the CPU definition computes `acc += w2t(i, j) * h[i]` with
 * `w2t = e2m1_to_f32(nibble) * e8m0_to_f32(scale)` and finishes with `acc * w * 4.0`, every
 * operation an FP32 rounding of its own and no fused multiply-add. The kernel performs the same
 * operations on the same values in the same order with __fmul_rn / __fadd_rn (never contracted),
 * with IEEE subnormals (no FTZ in the build), so its y is bit-identical to `sparse_w2`'s, signs of
 * zero included; only NaN payloads may differ (an E8M0 scale of 255 or a NaN in h).
 *
 * The device K08 (k_expert<X_MXFP4, 2, NB>) sums the same terms differently: the tensor core adds
 * 16 FP16 · E2M1 products at a time with its own internal ordering, each 32-row group is scaled
 * after its sum, and four warps' partial sums over group ranges are added at the end. Its y is
 * therefore not bit-identical to this kernel's (nor to the CPU reference K08); the two meet the
 * K06–K08 tolerance of CUDA_KERNELS.md §6.1, rel ≤ 5e-3 against the reference, which this y equals.
 *
 * The reduction is K08's code path, so for a given y, `out` is what K08 would write: equal to the
 * device K08's out up to the difference of their y, and to the CPU `sparse_w2`'s out within the
 * reduction's own rounding — the slot sums are bit-identical (both add the slots in order from
 * zero), the mean square is summed in a different order on the device, which can move a BF16
 * output by one step.
 *
 * Graph capture (CUDA_KERNELS.md §1.2): no host synchronisation, allocation or read of device data;
 * the grid is sized by the host-known bound rows·top_k and blocks without a route return after the
 * zero fill. The Groups arrays are resolved on the host (spk_groups_view, see common.cuh).
 */
#include "common.cuh"

#include "sparkplug_m2.h"

namespace {

constexpr uint32_t kThreads = 512;                 /* 16 warps */
constexpr uint32_t kWarps = kThreads / 32u;
constexpr uint32_t kTile = 256;                    /* latent columns per block: 8 per lane */
constexpr uint32_t kRound = 32;                    /* active rows per round */
constexpr uint32_t kRowsPerWarp = kRound / kWarps; /* 2 */
constexpr uint32_t kAhead = 4;                     /* rounds whose loads are in flight */
constexpr uint32_t kMaxRows = 16, kMaxTopK = 32;   /* k_expert_reduce knows a row's slots by the bits of a word */
constexpr uint32_t kReduceMaxLat = 8192;           /* k_expert_reduce keeps a row of y in shared memory */

static_assert(kRound % kWarps == 0 && kTile == 8u * 32u, "a lane takes 8 columns, a warp whole rows");

struct SparseP {
  const uint8_t* rec;      /* the copy: records `stride` apart */
  uint64_t stride;         /* bytes per record */
  uint64_t off_scales;     /* the scale plane inside a record: n_mid · k_lat / 2 */
  const uint16_t* h;       /* FP16 [rows·top_k, n_mid] */
  float* y;                /* f32 [rows·top_k, k_lat] */
  /* The Groups record's arrays, resolved by the launcher (see the note on spk_groups_view). */
  const int32_t* g_size;
  const int32_t* g_expert;
  const int32_t* g_count;
  const int32_t* g_token;
  const int32_t* g_slot;
  const float* g_weight;
  uint32_t n_mid, k_lat;
  uint32_t rows, top_k;
  uint32_t n_experts, maxg;
};

/* numerics::e2m1_to_f32: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives (nibble 8 is −0). */
__device__ __forceinline__ float e2m1_f32(uint32_t c) {
  const uint32_t m = c & 7u;
  const uint32_t bits = m >= 2u ? (m << 22) + 0x3F000000u : (m ? 0x3F000000u : 0u);
  return __uint_as_float(bits | ((c & 8u) << 28));
}

/* numerics::e8m0_to_f32: 2^(e − 127), 2^−127 as a subnormal for e = 0, NaN for e = 255. */
__device__ __forceinline__ float e8m0_f32(uint32_t e) { return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? e << 23 : 0x00400000u); }

/* One active row of a round as a lane holds it until its products are written. */
struct Row {
  uint32_t code;       /* the lane's 8 nibbles: column 8l + k in bits 4k … 4k + 3 */
  uint32_t s_lo, s_hi; /* the lane's 8 scales: column 8l + k in byte k */
  uint32_t act;        /* row << 16 | FP16 bits of h */
};

__global__ void __launch_bounds__(kThreads) k_w2_sparse(SparseP p) {
  extern __shared__ uint32_t smem[];
  uint32_t* act = smem;                    /* [n_mid] the route's active rows, increasing */
  float* prod = (float*)(smem + p.n_mid);  /* [kRound][kTile] products of a round, column 8l + k at k·32 + l */
  uint32_t* scratch = (uint32_t*)prod;     /* before the first round: entry count, group, warp counts */
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t q = blockIdx.x, R = p.rows * p.top_k;
  const uint32_t col_base = blockIdx.y * kTile;
  const uint32_t col_end = min(col_base + kTile, p.k_lat);

  /* 1. Entries of the record (each group's count clamped to [0, R], which keeps every entry
   *    below R where it is) and the group holding entry q. */
  if (warp == 0) {
    const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
    uint32_t base = 0u, gq = 0xFFFFFFFFu;
    for (uint32_t g0 = 0; g0 < size; g0 += 32u) {
      const uint32_t gi = g0 + lane;
      const uint32_t c = gi < size ? min((uint32_t)max(p.g_count[gi], 0), R) : 0u;
      uint32_t inc = c;
#pragma unroll
      for (uint32_t o = 1; o < 32u; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, o);
        if (lane >= o) inc += v;
      }
      const uint32_t start = base + inc - c;
      const uint32_t hit = __ballot_sync(0xFFFFFFFFu, q >= start && q < start + c);
      if (hit && gq == 0xFFFFFFFFu) gq = g0 + (uint32_t)__ffs(hit) - 1u;
      base += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    if (lane == 0) {
      scratch[0] = min(base, R);
      scratch[1] = gq;
    }
  }
  __syncthreads();
  const uint32_t total = scratch[0], gq = scratch[1];

  /* 2. Slot q without a route reads as zero. */
  bool routed = false;
  for (uint32_t i = tid; i < total; i += kThreads) {
    const uint32_t t = (uint32_t)p.g_token[i], s = (uint32_t)p.g_slot[i];
    routed |= t < p.rows && s < p.top_k && t * p.top_k + s == q;
  }
  if (!__syncthreads_or(routed)) {
    float* yq = p.y + (uint64_t)q * p.k_lat;
    for (uint32_t j = col_base + tid; j < col_end; j += kThreads) yq[j] = 0.0f;
  }

  /* 3. Route q. */
  if (gq == 0xFFFFFFFFu) return;
  const uint32_t e = (uint32_t)p.g_expert[gq];
  const uint32_t t = (uint32_t)p.g_token[q], s = (uint32_t)p.g_slot[q];
  if (t >= p.rows || s >= p.top_k) return;
  const uint64_t slot = (uint64_t)t * p.top_k + s;
  float* yrow = p.y + slot * p.k_lat;
  if (e >= p.n_experts) { /* no such expert: the route adds nothing */
    for (uint32_t j = col_base + tid; j < col_end; j += kThreads) yrow[j] = 0.0f;
    return;
  }
  const float wgt = p.g_weight[q];

  const uint16_t* hrow = p.h + slot * p.n_mid;
  const uint32_t steps = p.n_mid / 32u, st0 = warp * steps / kWarps, st1 = (warp + 1u) * steps / kWarps;
  uint32_t cnt = 0u;
  for (uint32_t st = st0; st < st1; st++) {
    const uint32_t v = hrow[st * 32u + lane];
    cnt += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, (v & 0x7FFFu) != 0u));
  }
  if (lane == 0) scratch[2u + warp] = cnt;
  __syncthreads();
  uint32_t off = 0u, n_act = 0u;
  for (uint32_t w = 0; w < kWarps; w++) {
    const uint32_t c = scratch[2u + w];
    off += w < warp ? c : 0u;
    n_act += c;
  }
  for (uint32_t st = st0; st < st1; st++) {
    const uint32_t i = st * 32u + lane;
    const uint32_t v = hrow[i];
    const bool on = (v & 0x7FFFu) != 0u;
    const uint32_t b = __ballot_sync(0xFFFFFFFFu, on);
    if (on) act[off + (uint32_t)__popc(b & ((1u << lane) - 1u))] = (i << 16) | v;
    off += (uint32_t)__popc(b);
  }
  __syncthreads();

  /* 4. Rounds. */
  const uint32_t col0 = col_base + 8u * lane;
  const bool col_on = col0 < p.k_lat;
  const uint32_t lw = p.k_lat / 8u; /* u32 words of a code row = u64 words of a scale row */
  const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
  const uint32_t* codes = (const uint32_t*)rec + (col0 >> 3);
  const uint2* scales = (const uint2*)(rec + p.off_scales) + (col0 >> 3);
  const uint32_t rounds = (n_act + kRound - 1u) / kRound;

  Row ring[kAhead][kRowsPerWarp];
  auto fetch = [&](Row(&rw)[kRowsPerWarp], uint32_t round) {
#pragma unroll
    for (uint32_t pr = 0; pr < kRowsPerWarp; pr++) {
      const uint32_t r = round * kRound + pr * kWarps + warp;
      Row x = {0u, 0u, 0u, 0u};
      if (r < n_act) {
        x.act = act[r];
        if (col_on) {
          const uint32_t i = x.act >> 16;
          x.code = __ldg(codes + (uint64_t)i * lw);
          const uint2 sc = __ldg(scales + (uint64_t)(i >> 5) * lw);
          x.s_lo = sc.x;
          x.s_hi = sc.y;
        }
      }
      rw[pr] = x;
    }
  };
#pragma unroll
  for (uint32_t d = 0; d < kAhead; d++) fetch(ring[d], d);

  float acc = 0.0f;
  for (uint32_t r0 = 0; r0 < rounds; r0 += kAhead) {
#pragma unroll
    for (uint32_t d = 0; d < kAhead; d++) {
      const uint32_t round = r0 + d;
      if (round >= rounds) break;
#pragma unroll
      for (uint32_t pr = 0; pr < kRowsPerWarp; pr++) {
        const Row x = ring[d][pr];
        const float hv = f16_to_f32((uint16_t)(x.act & 0xFFFFu));
        float* dst = prod + (pr * kWarps + warp) * kTile + lane;
#pragma unroll
        for (uint32_t k = 0; k < 8u; k++) {
          const uint32_t sb = ((k < 4u ? x.s_lo : x.s_hi) >> (8u * (k & 3u))) & 255u;
          dst[k * 32u] = __fmul_rn(__fmul_rn(e2m1_f32(x.code >> (4u * k)), e8m0_f32(sb)), hv);
        }
      }
      __syncthreads();
      if (round + kAhead < rounds) fetch(ring[d], round + kAhead);
      if (tid < kTile) {
        const uint32_t m = min(kRound, n_act - round * kRound);
        const float* src = prod + tid;
        if (m == kRound) {
#pragma unroll
          for (uint32_t r = 0; r < kRound; r++) acc = __fadd_rn(acc, src[r * kTile]);
        } else {
          for (uint32_t r = 0; r < m; r++) acc = __fadd_rn(acc, src[r * kTile]);
        }
      }
      __syncthreads();
    }
  }

  /* 5. */
  if (tid < kTile) {
    const uint32_t col = col_base + 8u * (tid & 31u) + (tid >> 5);
    if (col < p.k_lat) yrow[col] = __fmul_rn(__fmul_rn(acc, wgt), 4.0f);
  }
}

}  // namespace

extern "C" SpkStatus spk_m2_mxfp4_w2_sparse(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "L2 mxfp4_w2_sparse");
  const char* what = "L2 mxfp4_w2_sparse";
  const SpkWeight& w = a->experts;
  SPK_REQUIRE(rt, w.format == (uint32_t)SPK_M2_FMT_MXFP4_W2T, "%s: weight format %#x is not the sparse-W2 copy", what, w.format);
  const uint32_t nm = w.n, kl = w.k;
  SPK_REQUIRE(rt, nm > 0u && kl > 0u && nm % 32u == 0u && kl % 32u == 0u && nm <= (uint32_t)SPK_M2_W2_MAX_MID,
              "%s: unsupported geometry n_mid = %u, k_lat = %u (multiples of 32, n_mid <= %d)", what, nm, kl, (int)SPK_M2_W2_MAX_MID);
  const uint64_t codes = (uint64_t)nm * kl / 2u, record = codes + (uint64_t)(nm / 32u) * kl;
  SPK_REQUIRE(rt, w.dev && w.stride_bytes == record && w.bytes != 0u && w.bytes % record == 0u, "%s: record size does not match the geometry", what);
  SPK_REQUIRE(rt, a->rows >= 1u && a->rows <= kMaxRows && a->top_k >= 1u && a->top_k <= kMaxTopK, "%s: %u rows x %u routes (1..=%u rows, 1..=%u routes)", what,
              a->rows, a->top_k, kMaxRows, kMaxTopK);
  SPK_REQUIRE(rt, a->h && a->y && a->groups, "%s: needs the mid activations, the route outputs and the Groups record", what);
  const bool reduce = (a->flags & 1u) == 0u;
  SPK_REQUIRE(rt, !reduce || (a->out && a->latent_norm_weight), "%s: the reduction needs an output and the latent norm weight", what);
  if (((uintptr_t)w.dev & 7u) || ((uintptr_t)a->h & 1u) || ((uintptr_t)a->y & 3u)) {
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: the copy must be 8-byte aligned, h 2-byte and y 4-byte aligned", what);
  }
  if (reduce && kl > kReduceMaxLat) return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: latent width %u exceeds the reduction's shared memory", what, kl);

  SparseP p;
  p.rec = (const uint8_t*)w.dev;
  p.stride = record;
  p.off_scales = codes;
  p.h = (const uint16_t*)a->h;
  p.y = (float*)a->y;
  p.n_experts = (uint32_t)(w.bytes / record);
  const SpkGroupsView gv = spk_groups_view(a->groups, p.n_experts, a->rows, a->top_k);
  p.g_size = gv.size;
  p.g_expert = gv.expert;
  p.g_count = gv.count;
  p.g_token = gv.token;
  p.g_slot = gv.slot;
  p.g_weight = gv.weight;
  p.n_mid = nm;
  p.k_lat = kl;
  p.rows = a->rows;
  p.top_k = a->top_k;
  const uint32_t slots = a->rows * a->top_k;
  p.maxg = p.n_experts < slots ? p.n_experts : slots;

  const dim3 grid(slots, (kl + kTile - 1u) / kTile);
  const uint32_t smem = 4u * nm + 4u * kRound * kTile;
  k_w2_sparse<<<grid, kThreads, smem, spk_stream(rt)>>>(p);
  SPK_TRY(spk_launched(rt, "L2 w2_sparse"));
  if (!reduce) return SPK_OK;
  return spk_expert_reduce_launch(rt, a, kl);
}

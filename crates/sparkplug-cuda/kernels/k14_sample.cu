/* K14 sample_verify — in-graph sampling, verification and commit bookkeeping
 * (CUDA_KERNELS.md K14; sampler::sample_bounded and sampler::verify_commit).
 *
 * One block. Per row a greedy pick (full logits, or the candidates of the head screen); at a
 * temperature above 0 then the draw of sampler::draw over the tokens `min_p` keeps; finally one
 * thread advances the step control block. Over full logits a pre-pass on every SM makes the
 * greedy pick first (`k_pick_parts`): a row of 262144 logits was 39 µs in the one block.
 *
 * The draw is the reference's bit for bit, not approximately:
 *
 *   weights   w = exp64(logit/T − best/T): the quotient and the difference in single precision,
 *             correctly rounded and never fused (__fdiv_rn, __fsub_rn), then exp64 below — the
 *             same IEEE-754 double operations in the same order as numerics::exp64, each a
 *             __dmul_rn / __dadd_rn / __dsub_rn or an exact floor, which nvcc does not contract.
 *   kept      the tokens with w >= min_p, compacted by every thread of the block into shared
 *             memory in no particular order (an atomic counter), then ranked by (logit
 *             descending, id ascending) — a total order, so the list is the reference's sorted
 *             one. A token with logit/T − best/T < −8 has w < e^-8 < 0.005 <= min_p and is not
 *             weighed at all.
 *   sums      one thread adds the kept weights front to back in double precision, as
 *             sampler::draw does: top_k, top_p, and the inverse-CDF draw with the Philox4x32-10
 *             variate of (request seed, position).
 *
 * Limits. The working set holds SPK_SV_KEEP_MAX tokens per row (or `cap`, drawing from the
 * logits): a row that keeps more takes the greedy token and sets SCREEN_OVERFLOW, and the engine
 * samples the step on the host from the full logits. A control block that asks for a draw K14 does
 * not make (temperature > 1, min_p < 0.005) gets NUMERIC_FAULT rather than a silently different
 * token.
 */
#include "argmax.cuh"
#include "sparkplug_m2.h"

namespace {

/* ---- exp64: numerics::exp64, operation for operation ------------------------------------------ */

__device__ __forceinline__ double pow2i(int e) { return __longlong_as_double((long long)(e + 1023) << 52); }

__device__ __noinline__ double exp64(double x) {
  if (x != x) return x;
  if (x > 709.782712893384) return __longlong_as_double(0x7FF0000000000000ll);
  if (x < -745.1332191019412) return 0.0;
  const double inv_ln2 = __longlong_as_double(0x3FF71547652B82FEll);
  const double ln2_hi = __longlong_as_double(0x3FE62E42FEE00000ll);
  const double ln2_lo = __longlong_as_double(0x3DEA39EF35793C76ll);
  const double kf = floor(__dadd_rn(__dmul_rn(x, inv_ln2), 0.5));
  const double r = __dsub_rn(__dsub_rn(x, __dmul_rn(kf, ln2_hi)), __dmul_rn(kf, ln2_lo));
  /* 1/n! for n = 13 … 0: each a correctly rounded quotient of two exact doubles, folded here as
   * numerics::exp64 computes it. */
  double p = 1.0 / 6227020800.0;
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 2.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0);
  const int k = (int)kf, half = k >> 1;
  return __dmul_rn(__dmul_rn(p, pow2i(half)), pow2i(k - half));
}

/* sampler::weight's argument: logit/T − best/T in single precision. */
__device__ __forceinline__ float rel_logit(float logit, float t, float best_over_t) { return __fsub_rn(__fdiv_rn(logit, t), best_over_t); }

/* numerics::uniform_at: Philox4x32-10 keyed by the request seed, counter = the position. */
__device__ __forceinline__ float uniform_at(uint64_t seed, uint64_t position) {
  uint32_t c0 = (uint32_t)position, c1 = (uint32_t)(position >> 32), c2 = 0u, c3 = 0u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
  for (int round = 0; round < 10; round++) {
    if (round > 0) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n1 = (uint32_t)p1, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1, n3 = (uint32_t)p0;
    c0 = n0, c1 = n1, c2 = n2, c3 = n3;
  }
  return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

/* Arguments below this weigh less than e^-8 = 3.4e-4: under every min_p K14 accepts. */
constexpr float kRelFloor = -8.0f;
constexpr float kMinPFloor = 0.005f;

struct Draw {
  float temperature, top_p, min_p;
  uint32_t top_k, keep_max;
  uint64_t seed;
};

/* ---- the greedy pre-pass ------------------------------------------------------------------------- */

/* Block (b, r) picks among slice b of row r of the logits, `per` logits a slice, and leaves the pick
 * in out[r · SPK_PICK_PARTS + b] (an empty slice leaves pick_none). Folding a row's slices in
 * K14's block (`parts_pick`) gives the pick of block_pick over the whole row: pick_better orders
 * the non-NaN candidates totally, and the NaN-first rule is applied after the fold. */
__global__ void __launch_bounds__(1024) k_pick_parts(const float* logits, uint32_t vocab, uint32_t per, Pick* out) {
  spk_pdl_entry();
  __shared__ Pick red[32];
  const float* row = logits + (uint64_t)blockIdx.y * vocab;
  const uint32_t lo = blockIdx.x * per;
  const uint32_t hi = lo >= vocab ? lo : (per < vocab - lo ? lo + per : vocab);
  Pick best = pick_none();
#pragma unroll 4
  for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) best = pick_better(best, Pick{row[i], i});
  best = block_fold_pick(best, red);
  if (threadIdx.x == 0) out[blockIdx.y * SPK_PICK_PARTS + blockIdx.x] = best;
}

/* A row's pick from its `n_parts` pre-pass picks; every thread of the block calls it (barriers). */
__device__ __forceinline__ Pick parts_pick(const float* lg, const Pick* parts, uint32_t n_parts, Pick* red) {
  Pick best = pick_none();
  for (uint32_t i = threadIdx.x; i < n_parts; i += blockDim.x) best = pick_better(best, parts[i]);
  return pick_or_first(block_fold_pick(best, red), Pick{lg[0], 0u});
}

/* The sample of one row; every thread of the block calls it (barriers). Returns false when the
 * row keeps more than `d.keep_max` tokens. `*out` is written by thread 0. `parts` (or NULL): the
 * row's picks of the pre-pass, over full logits. */
__device__ __forceinline__ bool sample_row(const float* lg, const uint32_t* ids, uint32_t n, const Pick* parts, uint32_t n_parts, const Draw& d, uint64_t position,
                                           uint32_t* out, Pick* red, uint32_t* count, uint32_t* kid, float* klg, uint32_t* sid, double* sw) {
  const Pick best = parts ? parts_pick(lg, parts, n_parts, red) : block_pick(lg, ids, n, red);
  if (d.temperature == 0.0f) {
    if (threadIdx.x == 0) *out = best.id;
    return true;
  }
  if (threadIdx.x == 0) *count = 0u;
  __syncthreads();
  const float m = __fdiv_rn(best.v, d.temperature);
  const double min_p = (double)d.min_p;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float l = lg[i];
    const float x = rel_logit(l, d.temperature, m);
    if (!(x >= kRelFloor)) continue;
    if (!(exp64((double)x) >= min_p)) continue;
    const uint32_t slot = atomicAdd(count, 1u);
    if (slot < d.keep_max) {
      kid[slot] = ids ? ids[i] : i;
      klg[slot] = l;
    }
  }
  __syncthreads();
  const uint32_t kept = *count;
  if (kept == 0u || kept > d.keep_max) {
    /* Nothing weighable (a NaN best: the reference keeps the best candidate alone), or more than
     * the working set holds: the greedy token. */
    if (threadIdx.x == 0) *out = best.id;
    __syncthreads();
    return kept == 0u;
  }
  /* Rank by (logit descending, id ascending); equal pairs, which a candidate list should not
   * hold, keep distinct ranks by their slot. */
  for (uint32_t i = threadIdx.x; i < kept; i += blockDim.x) {
    const float li = klg[i];
    const uint32_t idi = kid[i];
    uint32_t rank = 0;
    for (uint32_t j = 0; j < kept; j++) {
      const float lj = klg[j];
      const uint32_t idj = kid[j];
      rank += (lj > li || (lj == li && (idj < idi || (idj == idi && j < i)))) ? 1u : 0u;
    }
    sid[rank] = idi;
    sw[rank] = exp64((double)rel_logit(li, d.temperature, m));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t keep = kept;
    if (d.top_k > 0u && d.top_k < keep) keep = d.top_k;
    if (d.top_p < 1.0f) {
      double z = 0.0;
      for (uint32_t i = 0; i < keep; i++) z = __dadd_rn(z, sw[i]);
      const double bound = __dmul_rn((double)d.top_p, z);
      double cum = 0.0;
      uint32_t c = 0;
      while (c < keep) {
        cum = __dadd_rn(cum, sw[c]);
        c++;
        if (cum >= bound) break;
      }
      keep = c > 0u ? c : 1u;
    }
    double z = 0.0;
    for (uint32_t i = 0; i < keep; i++) z = __dadd_rn(z, sw[i]);
    const double u = __dmul_rn((double)uniform_at(d.seed, position), z);
    double cum = 0.0;
    uint32_t pick = keep - 1u;
    for (uint32_t i = 0; i < keep; i++) {
      cum = __dadd_rn(cum, sw[i]);
      if (u < cum) {
        pick = i;
        break;
      }
    }
    *out = sid[pick];
  }
  __syncthreads();
  return true;
}

__global__ void __launch_bounds__(1024) k_sample_verify(SpkStepCtl* ctl, const uint32_t* cand_ids, const float* cand_logits, const float* logits, uint32_t* sampled,
                                                        uint32_t ops, uint32_t rows, uint32_t cap, uint32_t vocab, uint32_t ring_entries, const Pick* parts,
                                                        uint32_t n_parts) {
  spk_pdl_entry();
  __shared__ Pick red[32];
  __shared__ uint32_t count;
  __shared__ uint32_t kid[SPK_SV_KEEP_MAX];
  __shared__ float klg[SPK_SV_KEEP_MAX];
  __shared__ uint32_t sid[SPK_SV_KEEP_MAX];
  __shared__ double sw[SPK_SV_KEEP_MAX];
  uint32_t fault = 0, overflow = 0;
  if (ops & SPK_SV_SAMPLE) {
    Draw d;
    d.temperature = ctl->temperature;
    d.top_p = ctl->top_p;
    d.min_p = ctl->min_p;
    d.top_k = ctl->top_k;
    d.seed = ctl->request_seed;
    d.keep_max = (!cand_ids && cap != 0u && cap < (uint32_t)SPK_SV_KEEP_MAX) ? cap : (uint32_t)SPK_SV_KEEP_MAX;
    /* What K14 draws: temperature 0, or (0, 1] with min_p in [0.005, 1]. Anything else is greedy
     * here and a fault. */
    if (!(d.temperature == 0.0f || (d.temperature > 0.0f && d.temperature <= 1.0f && d.min_p >= kMinPFloor && d.min_p <= 1.0f))) {
      fault = SPK_CTL_NUMERIC_FAULT;
      d.temperature = 0.0f;
    }
    const uint64_t position = ctl->position;
    for (uint32_t r = 0; r < rows; r++) {
      const float* lg = cand_ids ? cand_logits + (uint64_t)r * cap : logits + (uint64_t)r * vocab;
      const uint32_t* ids = cand_ids ? cand_ids + (uint64_t)r * cap : nullptr;
      const uint32_t n = cand_ids ? ctl->cand_count[r] : vocab;
      const Pick* row_parts = parts ? parts + (uint64_t)r * SPK_PICK_PARTS : nullptr;
      if (!sample_row(lg, ids, n, row_parts, n_parts, d, position + r + 1u, sampled + r, red, &count, kid, klg, sid, sw)) overflow = SPK_CTL_SCREEN_OVERFLOW;
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (ops & SPK_SV_SAMPLE) {
    /* From the logits, K14 owns the overflow bit; a screened head's overflow stands. */
    uint32_t f = ctl->flags_out;
    if (!cand_ids) f &= ~(uint32_t)SPK_CTL_SCREEN_OVERFLOW;
    ctl->flags_out = f | overflow | fault;
  }
  if (ops & SPK_SV_VERIFY) {
    uint32_t k = ctl->k_drafts;
    if (k + 1u > rows) { /* fewer is a window padded to the length of its batch's */
      fault = SPK_CTL_NUMERIC_FAULT;
      k = rows - 1u;
    }
    uint32_t n_acc = 0;
    while (n_acc < k && sampled[n_acc] == ctl->window_ids[n_acc + 1u]) n_acc++;
    uint32_t n_emit = n_acc + 1u, flags = 0;
    const uint32_t n_stop = ctl->n_stop_ids < 16u ? ctl->n_stop_ids : 16u;
    for (uint32_t i = 0; i < n_emit; i++) {
      bool stop = false;
      for (uint32_t s = 0; s < n_stop; s++) stop |= sampled[i] == ctl->stop_ids[s];
      if (stop) {
        n_emit = i + 1u;
        flags |= SPK_CTL_STOP_HIT;
        break;
      }
    }
    const uint32_t commit = n_emit - 1u;
    ctl->n_acc = n_acc;
    ctl->n_emit = n_emit;
    for (uint32_t i = 0; i < 8u; i++) ctl->emit_ids[i] = i < n_emit ? sampled[i] : 0u;
    ctl->commit_row = commit;
    /* The head's flags of this step stand (sampler::verify_commit). */
    ctl->flags_out = flags | (ctl->flags_out & (SPK_CTL_NUMERIC_FAULT | SPK_CTL_SCREEN_OVERFLOW)) | fault;
    ctl->prev_position = ctl->position;
    ctl->prev_ring_base = ctl->ring_base;
    ctl->context_len = ctl->position + n_emit;
    ctl->position += n_emit;
    ctl->ring_base = (ctl->ring_base + 1u + commit) % (ring_entries ? ring_entries : 1u);
    ctl->window_ids[0] = sampled[commit];
    for (float& confidence : ctl->draft_confidence) confidence = 0.0f;
  }
}

/* The weights K14 gives `n` logits at `temperature` relative to `best`: sampler::weight on the
 * device, for the test that holds the two exp64 to the same bits. */
__global__ void k_sample_weights(const float* logits, double* weights, uint32_t n, float temperature, float best) {
  spk_pdl_entry();
  const float m = __fdiv_rn(best, temperature);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) weights[i] = exp64((double)rel_logit(logits[i], temperature, m));
}

}  // namespace

extern "C" SpkStatus spk_k_sample_verify(SpkRt* rt, const SpkSampleArgs* a) {
  SPK_ARGS(rt, a, "K14");
  SPK_REQUIRE(rt, a->ctl && a->sampled, "K14: null control block or output");
  SPK_REQUIRE(rt, a->rows >= 1 && a->rows <= 8, "K14: sample_verify handles 1..=8 rows");
  if (a->ops & SPK_SV_SAMPLE) {
    SPK_REQUIRE(rt, a->cand_ids ? a->cand_logits != nullptr : (a->logits != nullptr && a->vocab > 0), "K14: no candidates to sample from");
  }
  static_assert(SPK_PICK_ROWS >= 8, "a window of 8 rows");
  const bool pre = (a->ops & SPK_SV_SAMPLE) && !a->cand_ids;
  uint32_t n_parts = 0;
  if (pre) {
    /* Slices of 4096 logits or more, about one block per SM over the window. */
    const uint32_t by_size = (a->vocab + 4095u) / 4096u, by_sm = ((uint32_t)rt->sm_count + a->rows - 1u) / a->rows;
    n_parts = by_size < by_sm ? by_size : by_sm;
    n_parts = n_parts < SPK_PICK_PARTS ? (n_parts > 0u ? n_parts : 1u) : SPK_PICK_PARTS;
    const uint32_t per = (a->vocab + n_parts - 1u) / n_parts;
    spk_launch(rt, k_pick_parts, dim3(n_parts, a->rows), 1024, 0, (const float*)a->logits, a->vocab, per, (Pick*)rt->pick_parts);
    SPK_TRY(spk_launched(rt, "K14 pick_parts"));
  }
  spk_launch(rt, k_sample_verify, 1, 1024, 0, a->ctl, a->cand_ids, a->cand_logits, (const float*)a->logits, a->sampled, a->ops, a->rows, a->cap, a->vocab, a->ring_entries,
             pre ? (const Pick*)rt->pick_parts : (const Pick*)nullptr, n_parts);
  return spk_launched(rt, "K14 sample_verify");
}

extern "C" SpkStatus spk_m2_sample_weights(SpkRt* rt, const float* logits, double* weights, uint32_t n, float temperature, float best) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, logits && weights && n > 0 && temperature > 0.0f, "sample_weights: null buffers, no logits or temperature <= 0");
  spk_launch(rt, k_sample_weights, 48, 256, 0, logits, weights, n, temperature, best);
  return spk_launched(rt, "K14 sample_weights");
}

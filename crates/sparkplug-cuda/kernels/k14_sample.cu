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
#include "sampler_math.cuh"
#include "sparkplug_m2.h"

namespace {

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
    if (k >= rows) { /* fewer is a window padded to the length of its batch's */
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

/* ---- the residual rule (SPK_SV_COUPLED) --------------------------------------------------------
 *
 * k_sample_coupled is k_sample_verify over candidates with one more way to draw a row. It has the
 * steps of sample_row and of the verification above as functions of its own (rank_row, truncate_row,
 * draw_row, verify_window), operation for operation, so that k_sample_verify is the kernel it was:
 * tests/sample.rs holds both kernels to the reference backend bit for bit, the rows of
 * k_sample_coupled that are behind no sampled draft included. A change to one is a change to both. */

/* What min_p keeps of one row, ranked; every thread of the block calls it (barriers). Leaves the
 * row's greedy pick in `*best` and returns the number kept: `sid` and `sw` hold their ids and weights
 * by (logit descending, id ascending) unless it is 0 (nothing weighable: a NaN best, of which the
 * reference keeps the best candidate alone) or above `d.keep_max` (more than the working set
 * holds). `parts` (or NULL): the row's picks of the pre-pass, over full logits. */
__device__ __forceinline__ uint32_t rank_row(const float* lg, const uint32_t* ids, uint32_t n, const Pick* parts, uint32_t n_parts, const Draw& d, Pick* best, Pick* red,
                                             uint32_t* count, uint32_t* kid, float* klg, uint32_t* sid, double* sw) {
  *best = parts ? parts_pick(lg, parts, n_parts, red) : block_pick(lg, ids, n, red);
  if (threadIdx.x == 0) *count = 0u;
  __syncthreads();
  const float m = __fdiv_rn(best->v, d.temperature);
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
  if (kept == 0u || kept > d.keep_max) return kept;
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
  return kept;
}

/* How many of the `kept` ranked weights top_k and top_p leave, and their sum in `*z`: one thread. */
__device__ __forceinline__ uint32_t truncate_row(const double* sw, uint32_t kept, const Draw& d, double* z_out) {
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
  *z_out = z;
  return keep;
}

/* The inverse-CDF draw over the first `keep` ranked weights, of sum `z`: one thread. */
__device__ __forceinline__ uint32_t draw_row(const uint32_t* sid, const double* sw, uint32_t keep, double z, const Draw& d, uint64_t position) {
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
  return sid[pick];
}

/* The sample of one row, which is sample_row's; every thread of the block calls it (barriers).
 * Returns false when the row keeps more than `d.keep_max` tokens. `*out` is written by thread 0. */
__device__ __forceinline__ bool plain_row(const float* lg, const uint32_t* ids, uint32_t n, const Pick* parts, uint32_t n_parts, const Draw& d, uint64_t position,
                                           uint32_t* out, Pick* red, uint32_t* count, uint32_t* kid, float* klg, uint32_t* sid, double* sw) {
  if (d.temperature == 0.0f) {
    const Pick best = parts ? parts_pick(lg, parts, n_parts, red) : block_pick(lg, ids, n, red);
    if (threadIdx.x == 0) *out = best.id;
    return true;
  }
  Pick best;
  const uint32_t kept = rank_row(lg, ids, n, parts, n_parts, d, &best, red, count, kid, klg, sid, sw);
  if (kept == 0u || kept > d.keep_max) {
    /* Nothing weighable, or more than the working set holds: the greedy token. */
    if (threadIdx.x == 0) *out = best.id;
    __syncthreads();
    return kept == 0u;
  }
  if (threadIdx.x == 0) {
    double z;
    const uint32_t keep = truncate_row(sw, kept, d, &z);
    *out = draw_row(sid, sw, keep, z, d, position);
  }
  __syncthreads();
  return true;
}

/* The parameters K14 draws with, from the control block; `*fault` if they are none it draws with:
 * temperature 0, or (0, 1] with min_p in [0.005, 1]. Anything else is greedy here and a fault. */
__device__ __forceinline__ Draw draw_of(const SpkStepCtl* ctl, uint32_t keep_max, uint32_t* fault) {
  Draw d;
  d.temperature = ctl->temperature;
  d.top_p = ctl->top_p;
  d.min_p = ctl->min_p;
  d.top_k = ctl->top_k;
  d.seed = ctl->request_seed;
  d.keep_max = keep_max;
  if (!(d.temperature == 0.0f || (d.temperature > 0.0f && d.temperature <= 1.0f && d.min_p >= kMinPFloor && d.min_p <= 1.0f))) {
    *fault = SPK_CTL_NUMERIC_FAULT;
    d.temperature = 0.0f;
  }
  return d;
}

/* VERIFY: sampler::verify_commit over the window's `rows` samples; one thread. */
__device__ __forceinline__ void verify_window(SpkStepCtl* ctl, const uint32_t* sampled, uint32_t rows, uint32_t ring_entries, uint32_t fault) {
  uint32_t k = ctl->k_drafts;
  if (k >= rows) { /* fewer is a window padded to the length of its batch's */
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

/* The weight of `token` in a draft's record, or a negative number: the first entry that holds it. */
__device__ __forceinline__ float record_weight(const SpkDraft* rec, uint32_t n, uint32_t token) {
  for (uint32_t i = 0; i < n; i++) {
    if (rec->ids[i] == token) return rec->weights[i];
  }
  return -1.0f;
}

/* The sample of one row behind the sampled draft `rec` (n > 0 tokens): sampled_drafts::coupled_bounded,
 * operation for operation. Every thread of the block calls it (barriers); as sample_row otherwise, at
 * a temperature above 0.
 *
 * With p the ranked weights top_k and top_p leave over their sum, and q the record's weights over
 * theirs: the draft if p(d) >= q(d) or u_accept < p(d) / q(d); otherwise the inverse-CDF draw with
 * u_residual over max(p - q, 0) in ranked order, divided by its sum. `sw` becomes the residual in
 * place. A record that does not hold its draft with a weight above 0 vouches for nothing: the plain
 * draw. */
__device__ __forceinline__ bool coupled_row(const float* lg, const uint32_t* ids, uint32_t n, const SpkDraft* rec, uint32_t rec_n, const Draw& d, uint64_t position,
                                            uint32_t* out, Pick* red, uint32_t* count, uint32_t* kid, float* klg, uint32_t* sid, double* sw, uint32_t* keep_s,
                                            double* sums) {
  Pick best;
  const uint32_t kept = rank_row(lg, ids, n, nullptr, 0u, d, &best, red, count, kid, klg, sid, sw);
  if (kept == 0u || kept > d.keep_max) {
    if (threadIdx.x == 0) *out = best.id;
    __syncthreads();
    return kept == 0u;
  }
  const uint32_t draft = rec->token;
  double target = 0.0;
  if (threadIdx.x == 0) {
    double all = 0.0;
    for (uint32_t i = 0; i < rec_n; i++) all = __dadd_rn(all, (double)rec->weights[i]);
    const float wd = record_weight(rec, rec_n, draft);
    const double q_draft = wd >= 0.0f ? __ddiv_rn((double)wd, all) : 0.0;
    double z;
    const uint32_t keep = truncate_row(sw, kept, d, &z);
    *keep_s = 0u; /* 0: the token is out */
    if (!(all > 0.0 && q_draft > 0.0)) {
      *out = draw_row(sid, sw, keep, z, d, position);
    } else {
      for (uint32_t i = 0; i < keep; i++) {
        if (sid[i] == draft) {
          target = __ddiv_rn(sw[i], z);
          break;
        }
      }
      if (target >= q_draft || uniform53(d.seed, position, SPK_STREAM_ACCEPT) < __ddiv_rn(target, q_draft)) {
        *out = draft;
      } else {
        *keep_s = keep;
        sums[0] = z;
        sums[1] = all;
      }
    }
  }
  __syncthreads();
  const uint32_t keep = *keep_s;
  if (keep == 0u) return true;
  const double z = sums[0], all = sums[1];
  for (uint32_t i = threadIdx.x; i < keep; i += blockDim.x) {
    const float w = record_weight(rec, rec_n, sid[i]);
    const double q = w >= 0.0f ? __ddiv_rn((double)w, all) : 0.0;
    const double left = __dsub_rn(__ddiv_rn(sw[i], z), q);
    sw[i] = left > 0.0 ? left : 0.0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double left = 0.0;
    for (uint32_t i = 0; i < keep; i++) left = __dadd_rn(left, sw[i]);
    if (left <= 0.0) {
      /* Only rounding leads here: a rejection means the target had mass elsewhere. */
      *out = target > 0.0 ? draft : sid[0];
    } else {
      const double u = uniform53(d.seed, position, SPK_STREAM_RESIDUAL);
      double cum = 0.0;
      uint32_t pick = 0;
      for (uint32_t i = 0; i < keep; i++) {
        const double v = __ddiv_rn(sw[i], left);
        if (v > 0.0) {
          pick = i;
          cum = __dadd_rn(cum, v);
          if (u < cum) break;
        }
      }
      *out = sid[pick];
    }
  }
  __syncthreads();
  return true;
}

/* SAMPLE over the candidates of a screened head, and VERIFY, as k_sample_verify; a row behind a
 * sampled draft takes the residual rule (coupled_row). Row r is behind draft r of the current
 * generation of the control block's records if those were made for this window (their position is
 * the control block's), the window still holds drafts 0..=r as they were drawn, r is a draft of the
 * window and its record has a distribution (sampled_drafts::Records::vouched). */
__global__ void __launch_bounds__(1024) k_sample_coupled(SpkStepCtl* ctl, const uint32_t* cand_ids, const float* cand_logits, uint32_t* sampled, uint32_t ops, uint32_t rows,
                                                         uint32_t cap, uint32_t ring_entries) {
  spk_pdl_entry();
  __shared__ Pick red[32];
  __shared__ uint32_t count, keep_s;
  __shared__ double sums[2];
  __shared__ uint32_t kid[SPK_SV_KEEP_MAX];
  __shared__ float klg[SPK_SV_KEEP_MAX];
  __shared__ uint32_t sid[SPK_SV_KEEP_MAX];
  __shared__ double sw[SPK_SV_KEEP_MAX];
  uint32_t fault = 0, overflow = 0;
  const Draw d = draw_of(ctl, (uint32_t)SPK_SV_KEEP_MAX, &fault);
  const uint64_t position = ctl->position;
  const SpkDraftGen* gen = (ctl->draft_records != 0u && ctl->draft_temperature > 0.0f) ? (const SpkDraftGen*)ctl->draft_records + (ctl->draft_gen & 1u) : nullptr;
  const uint32_t k = ctl->k_drafts < (uint32_t)SPK_DRAFT_SLOTS ? ctl->k_drafts : (uint32_t)SPK_DRAFT_SLOTS;
  bool same = gen && d.temperature > 0.0f && gen->position == position;
  for (uint32_t r = 0; r < rows; r++) {
    const float* lg = cand_logits + (uint64_t)r * cap;
    const uint32_t* ids = cand_ids + (uint64_t)r * cap;
    const uint32_t n = ctl->cand_count[r];
    const SpkDraft* rec = nullptr;
    uint32_t rec_n = 0;
    same = same && r < k && gen->drafts[r].token == ctl->window_ids[r + 1u];
    if (same) {
      rec = &gen->drafts[r];
      rec_n = rec->n < (uint32_t)SPK_DRAFT_KEEP ? rec->n : (uint32_t)SPK_DRAFT_KEEP;
    }
    const bool fits = rec_n > 0u ? coupled_row(lg, ids, n, rec, rec_n, d, position + r + 1u, sampled + r, red, &count, kid, klg, sid, sw, &keep_s, sums)
                                 : plain_row(lg, ids, n, nullptr, 0u, d, position + r + 1u, sampled + r, red, &count, kid, klg, sid, sw);
    if (!fits) overflow = SPK_CTL_SCREEN_OVERFLOW;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  /* A screened head's overflow stands. */
  ctl->flags_out |= overflow | fault;
  if (ops & SPK_SV_VERIFY) verify_window(ctl, sampled, rows, ring_entries, fault);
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
  if ((a->ops & SPK_SV_COUPLED) && (a->ops & SPK_SV_SAMPLE) && a->cand_ids) {
    /* Opt-in (sampled drafts): the rows behind sampled drafts take the residual rule. Every other
     * program launches the kernel below, with the arguments it always had. */
    spk_launch(rt, k_sample_coupled, 1, 1024, 0, a->ctl, a->cand_ids, a->cand_logits, a->sampled, a->ops, a->rows, a->cap, a->ring_entries);
    return spk_launched(rt, "K14 sample_coupled");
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

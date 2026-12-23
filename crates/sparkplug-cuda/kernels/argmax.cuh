/* argmax.cuh — the greedy pick shared by K13 (ARGMAX) and K14 (temperature 0): the largest logit,
 * ties to the lower id, exactly as sampler::sample_candidates and the reference head scan it.
 * NaN never wins a comparison; if the first candidate is NaN (or nothing compares), it is the pick.
 */
#ifndef SPARKPLUG_ARGMAX_CUH
#define SPARKPLUG_ARGMAX_CUH

#include "common.cuh"

struct Pick {
  float v;
  uint32_t id;
};

__device__ __forceinline__ Pick pick_better(Pick a, Pick b) { return (b.v > a.v || (b.v == a.v && b.id < a.id)) ? b : a; }

/* What a fold starts from: every candidate, -inf included, beats it, and NaN never does. */
__device__ __forceinline__ Pick pick_none() { return Pick{-INFINITY, 0xFFFFFFFFu}; }

/* The fold of every thread's pick over the block; every thread of the block must call it (it
 * contains barriers) and every thread gets the result. On the non-NaN candidates pick_better is a
 * total order (value descending, id ascending), so the fold does not depend on which thread held
 * which candidate. `red` is shared scratch for a pick per warp of the block. */
__device__ __forceinline__ Pick block_fold_pick(Pick best, Pick* red) {
  for (int o = 16; o > 0; o >>= 1) {
    Pick other;
    other.v = __shfl_xor_sync(0xFFFFFFFFu, best.v, o);
    other.id = __shfl_xor_sync(0xFFFFFFFFu, best.id, o);
    best = pick_better(best, other);
  }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
  __syncthreads();
  Pick all = pick_none();
  for (uint32_t w = 0; w < (blockDim.x + 31u) / 32u; w++) all = pick_better(all, red[w]);
  __syncthreads();
  return all;
}

/* The pick when the first candidate is NaN or nothing compared: the first candidate. */
__device__ __forceinline__ Pick pick_or_first(Pick all, Pick first) { return (isnan(first.v) || all.id == 0xFFFFFFFFu) ? first : all; }

/* Block-wide greedy pick of `n` candidates, with its logit; every thread of the block must call it
 * (it contains barriers). `ids` == NULL means candidate i has id i. `red` is shared scratch for a
 * pick per warp of the block. */
__device__ __forceinline__ Pick block_pick(const float* logits, const uint32_t* ids, uint32_t n, Pick* red) {
  Pick best = pick_none();
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const Pick c = {logits[i], ids ? ids[i] : i};
    best = pick_better(best, c);
  }
  const Pick all = block_fold_pick(best, red);
  return pick_or_first(all, Pick{logits[0], ids ? ids[0] : 0u});
}

__device__ __forceinline__ uint32_t block_argmax(const float* logits, const uint32_t* ids, uint32_t n, Pick* red) {
  return block_pick(logits, ids, n, red).id;
}

#endif /* SPARKPLUG_ARGMAX_CUH */

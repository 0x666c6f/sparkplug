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

/* Block-wide greedy pick of `n` candidates, with its logit; every thread of the block must call it
 * (it contains barriers). `ids` == NULL means candidate i has id i. `red` is shared scratch for 32
 * picks. */
__device__ __forceinline__ Pick block_pick(const float* logits, const uint32_t* ids, uint32_t n, Pick* red) {
  Pick best = {-INFINITY, 0xFFFFFFFFu};
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const Pick c = {logits[i], ids ? ids[i] : i};
    best = pick_better(best, c);
  }
  for (int o = 16; o > 0; o >>= 1) {
    Pick other;
    other.v = __shfl_xor_sync(0xFFFFFFFFu, best.v, o);
    other.id = __shfl_xor_sync(0xFFFFFFFFu, best.id, o);
    best = pick_better(best, other);
  }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
  __syncthreads();
  Pick all = {-INFINITY, 0xFFFFFFFFu};
  for (uint32_t w = 0; w < (blockDim.x + 31u) / 32u; w++) all = pick_better(all, red[w]);
  __syncthreads();
  const Pick first = {logits[0], ids ? ids[0] : 0u};
  return (isnan(first.v) || all.id == 0xFFFFFFFFu) ? first : all;
}

__device__ __forceinline__ uint32_t block_argmax(const float* logits, const uint32_t* ids, uint32_t n, Pick* red) {
  return block_pick(logits, ids, n, red).id;
}

#endif /* SPARKPLUG_ARGMAX_CUH */

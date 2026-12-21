/* K14 sample_verify — in-graph greedy sampling, verification and commit bookkeeping
 * (CUDA_KERNELS.md K14; sampler::sample_candidates at temperature 0 and sampler::verify_commit).
 *
 * One block: an argmax per row (full logits, or the candidates of the head screen), then one
 * thread advances the step control block. Integer logic throughout, so the result is bit-exact.
 *
 * Stochastic sampling (temperature > 0) is not done on the device in M1: the backend reports
 * `in_graph_stochastic = false` and the engine samples such requests on the host. A control block
 * that asks for it anyway gets NUMERIC_FAULT rather than a silently greedy token.
 */
#include "argmax.cuh"

namespace {

__global__ void __launch_bounds__(1024) k_sample_verify(SpkStepCtl* ctl, const uint32_t* cand_ids, const float* cand_logits, const float* logits, uint32_t* sampled,
                                                        uint32_t ops, uint32_t rows, uint32_t cap, uint32_t vocab, uint32_t ring_entries) {
  spk_pdl_entry();
  __shared__ Pick red[32];
  if (ops & SPK_SV_SAMPLE) {
    for (uint32_t r = 0; r < rows; r++) {
      uint32_t best;
      if (cand_ids) {
        best = block_argmax(cand_logits + (uint64_t)r * cap, cand_ids + (uint64_t)r * cap, ctl->cand_count[r], red);
      } else {
        best = block_argmax(logits + (uint64_t)r * vocab, nullptr, vocab, red);
      }
      if (threadIdx.x == 0) sampled[r] = best;
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  uint32_t fault = 0;
  if ((ops & SPK_SV_SAMPLE) && ctl->temperature != 0.0f) fault = SPK_CTL_NUMERIC_FAULT;
  if (ops & SPK_SV_VERIFY) {
    uint32_t k = ctl->k_drafts;
    if (k + 1u != rows) {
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
  } else if (fault) {
    ctl->flags_out |= fault;
  }
}

}  // namespace

extern "C" SpkStatus spk_k_sample_verify(SpkRt* rt, const SpkSampleArgs* a) {
  SPK_ARGS(rt, a, "K14");
  SPK_REQUIRE(rt, a->ctl && a->sampled, "K14: null control block or output");
  SPK_REQUIRE(rt, a->rows >= 1 && a->rows <= 8, "K14: sample_verify handles 1..=8 rows");
  if (a->ops & SPK_SV_SAMPLE) {
    SPK_REQUIRE(rt, a->cand_ids ? a->cand_logits != nullptr : (a->logits != nullptr && a->vocab > 0), "K14: no candidates to sample from");
  }
  spk_launch(rt, k_sample_verify, 1, 1024, 0, a->ctl, a->cand_ids, a->cand_logits, (const float*)a->logits, a->sampled, a->ops, a->rows, a->cap, a->vocab, a->ring_entries);
  return spk_launched(rt, "K14 sample_verify");
}

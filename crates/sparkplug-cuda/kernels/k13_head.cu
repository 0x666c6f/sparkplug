/* K13 head_screen — the LM head (CUDA_KERNELS.md K13). M1 implements the exact path: the full
 * INT4-g32 head as one weight-stationary K03 launch storing FP32 logits, then one block that
 * raises NUMERIC_FAULT on a non-finite logit and, on request, takes the argmax.
 * The Q2 screen and the rescore (SCREEN, RESCORE) are M2 work and report SPK_E_UNSUPPORTED.
 */
#include "argmax.cuh"

namespace {

__global__ void __launch_bounds__(1024) k_head_post(const float* logits, uint32_t vocab, uint32_t rows, uint32_t row_sel, const uint32_t* shortlist,
                                                    uint32_t* argmax_out, SpkStepCtl* ctl) {
  __shared__ Pick red[32];
  __shared__ uint32_t bad;
  const uint32_t first = row_sel == SPK_ROWS_COMMIT ? ctl->commit_row : 0u;
  const uint32_t count = row_sel == SPK_ROWS_COMMIT ? 1u : rows;
  if (threadIdx.x == 0) bad = 0;
  __syncthreads();
  for (uint32_t r = first; r < first + count; r++) {
    const float* row = logits + (uint64_t)r * vocab;
    uint32_t mine = 0;
    for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) mine |= (uint32_t)!isfinite(row[i]);
    if (mine) bad = 1;   /* benign race: every writer stores 1 */
    if (argmax_out) {
      const uint32_t best = block_argmax(row, nullptr, vocab, red);
      if (threadIdx.x == 0) argmax_out[r] = shortlist ? shortlist[best] : best;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && bad && ctl) ctl->flags_out |= SPK_CTL_NUMERIC_FAULT;
}

}  // namespace

extern "C" SpkStatus spk_k_head_screen(SpkRt* rt, const SpkHeadArgs* a) {
  SPK_ARGS(rt, a, "K13");
  if (a->ops & (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE)) return spk_fail(rt, SPK_E_UNSUPPORTED, "K13: the Q2 screen and rescore are not implemented (M2)");
  if (!(a->ops & SPK_HEAD_FULL)) return SPK_OK;
  if (!a->logits) return spk_fail(rt, SPK_E_UNSUPPORTED, "K13: the full head needs a logits buffer");
  const bool argmax = (a->ops & SPK_HEAD_ARGMAX) != 0;
  SPK_REQUIRE(rt, !argmax || a->argmax_out, "K13: ARGMAX without an output");
  SPK_REQUIRE(rt, a->row_sel != SPK_ROWS_COMMIT || a->ctl, "K13: ROWS_COMMIT needs the step control block");
  SpkLinearArgs l = {};
  l.w = a->head;
  l.x = a->x;
  l.y = a->logits;
  l.ctl = a->ctl;
  l.epilogue = SPK_EPI_F32;
  l.rows = a->rows;
  l.row_sel = a->row_sel;
  SPK_TRY(spk_linear_launch(rt, &l, "K13"));
  if (a->ctl || argmax) {
    k_head_post<<<1, 1024, 0, rt->stream>>>((const float*)a->logits, a->head.n, a->rows, a->row_sel, argmax ? a->shortlist : nullptr, argmax ? a->argmax_out : nullptr, a->ctl);
    SPK_TRY(spk_launched(rt, "K13 head_post"));
  }
  return SPK_OK;
}

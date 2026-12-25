/* K13 head_screen — the LM head (CUDA_KERNELS.md K13). The exact path: the full INT4-g32 head as
 * a weight-stationary K03 launch storing FP32 logits, every row of the window with the bits it has
 * alone (a second launch above four rows), then `k_head_post`, which raises
 * NUMERIC_FAULT on a non-finite logit and, on request, takes the argmax. The Q2 screen and its
 * exact rescore (SCREEN, RESCORE): k13_screen.cu, after the full head when both are asked for (the
 * audit). A screen call tagged SPK_M2_HEAD_DRAFT is L1's (spk_m2_draft_head_screen).
 */
#include "argmax.cuh"
#include "sparkplug_m2.h"

namespace {

/* The finiteness check runs on as many blocks as the launcher gives it (a thread's elements are
 * strided by the whole grid, so a warp reads whole lines); the argmax needs the row in one block. */
__global__ void __launch_bounds__(1024) k_head_post(const float* logits, uint32_t vocab, uint32_t rows, uint32_t row_sel, const uint32_t* shortlist,
                                                    uint32_t* argmax_out, uint64_t argmax_stride, SpkStepCtl* ctl) {
  spk_pdl_entry();
  __shared__ Pick red[32];
  const uint32_t first = row_sel == SPK_ROWS_COMMIT ? ctl->commit_row : 0u;
  const uint32_t count = row_sel == SPK_ROWS_COMMIT ? 1u : rows;
  const uint32_t stride = gridDim.x * blockDim.x;
  uint32_t bad = 0;
  for (uint32_t r = first; r < first + count; r++) {
    const float* row = logits + (uint64_t)r * vocab;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) bad |= (uint32_t)!isfinite(row[i]);
    if (argmax_out) {
      const uint32_t best = block_argmax(row, nullptr, vocab, red);
      if (threadIdx.x == 0) *row_at(argmax_out, argmax_stride, r) = shortlist ? shortlist[best] : best;
    }
  }
  if (bad && ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
}

}  // namespace

extern "C" SpkStatus spk_k_head_screen(SpkRt* rt, const SpkHeadArgs* a) {
  SPK_ARGS(rt, a, "K13");
  const bool screen = (a->ops & (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE)) != 0;
  if (screen && a->reserved == SPK_M2_HEAD_DRAFT) return spk_m2_draft_head_screen(rt, a);
  if (!(a->ops & SPK_HEAD_FULL)) return screen ? spk_head_q2_screen(rt, a) : SPK_OK;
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
  SPK_TRY(spk_linear_launch(rt, &l, "K13", true));
  if (a->ctl || argmax) {
    /* One block for the argmax; otherwise a block per 8 lines of logits, at most one per SM. */
    const uint64_t want = argmax ? 1u : ((uint64_t)a->head.n * (a->row_sel == SPK_ROWS_COMMIT ? 1u : a->rows) + 262143u) / 262144u * 32u;
    const uint32_t blocks = (uint32_t)(want < (uint64_t)rt->sm_count ? (want > 0 ? want : 1u) : (uint64_t)rt->sm_count);
    spk_launch(rt, k_head_post, blocks, 1024, 0, (const float*)a->logits, a->head.n, a->rows, a->row_sel, argmax ? a->shortlist : nullptr,
               argmax ? a->argmax_out : nullptr, a->argmax_stride ? (uint64_t)a->argmax_stride : sizeof(uint32_t), a->ctl);
    SPK_TRY(spk_launched(rt, "K13 head_post"));
  }
  return screen ? spk_head_q2_screen(rt, a) : SPK_OK;
}

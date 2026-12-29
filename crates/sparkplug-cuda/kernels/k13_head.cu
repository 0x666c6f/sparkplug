/* K13 head_screen — the LM head (CUDA_KERNELS.md K13). The exact path: the full INT4-g32 head as
 * a weight-stationary K03 launch storing FP32 logits, every row of the window with the bits it has
 * alone (a second launch above four rows), then `k_head_post`, which raises
 * NUMERIC_FAULT on a non-finite logit and, on request, takes the argmax. The full head of several
 * entries is one such launch over all their rows, and `k_head_check` in place of `k_head_post`. The Q2 screen and its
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

/* The finiteness check of several entries at once: a logit that is no number is the fault of the entry whose
 * `entry_rows` rows it is in, and of no other. `ctl_stride` is a parameter for row_at's reason. */
__global__ void __launch_bounds__(1024) k_head_check(const float* logits, uint32_t vocab, uint32_t rows, uint32_t entry_rows, SpkStepCtl* ctl,
                                                     uint64_t ctl_stride) {
  spk_pdl_entry();
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t first = 0, e = 0; first < rows; first += entry_rows, e++) {
    uint32_t bad = 0;
    for (uint32_t r = first; r < first + entry_rows; r++) {
      const float* row = logits + (uint64_t)r * vocab;
      for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) bad |= (uint32_t)!isfinite(row[i]);
    }
    if (bad) atomicOr(&row_at(ctl, ctl_stride, e)->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
  }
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
  /* Only the bare full head has kernels for several entries (device.rs splits every other call). */
  const bool shared = a->entry_rows != 0 && a->entry_rows < a->rows;
  SPK_REQUIRE(rt, !shared || (a->ops == SPK_HEAD_FULL && a->ctl && a->row_sel == SPK_ROWS_ALL && a->rows % a->entry_rows == 0 &&
                              a->rows <= SPK_STEP_ROWS && a->rows / a->entry_rows <= SPK_MAX_ENTRIES),
              "K13: %u rows, %u an entry: not a full head that entries can share", a->rows, a->entry_rows);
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
    if (shared) {
      spk_launch(rt, k_head_check, blocks, 1024, 0, (const float*)a->logits, a->head.n, a->rows, a->entry_rows, a->ctl, (uint64_t)sizeof(SpkStepCtl));
      return spk_launched(rt, "K13 head_check");
    }
    spk_launch(rt, k_head_post, blocks, 1024, 0, (const float*)a->logits, a->head.n, a->rows, a->row_sel, argmax ? a->shortlist : nullptr,
               argmax ? a->argmax_out : nullptr, a->argmax_stride ? (uint64_t)a->argmax_stride : sizeof(uint32_t), a->ctl);
    SPK_TRY(spk_launched(rt, "K13 head_post"));
  }
  return screen ? spk_head_q2_screen(rt, a) : SPK_OK;
}

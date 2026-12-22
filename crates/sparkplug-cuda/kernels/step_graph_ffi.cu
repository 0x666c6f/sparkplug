/* step_graph_ffi.cu — the step-graph glue of M2 (sparkplug_m2.h; ROADMAP.md §5 items 3, 3a, 3b).
 *
 * A captured graph bakes every pointer its kernels take. What differs from one step to the next —
 * which slots decode, how many drafts each holds, which entries are padding — therefore reaches
 * the kernels through memory at fixed addresses: the working records ctls[b] and entry_slots[b].
 * The two kernels here keep those records, and are the first and the last node of a graph:
 *
 *   k_sg_begin   batched graphs only: loads the working records from the batch view's window
 *   k_sg_end     moves the drafter's proposals into the next window, stores the live records
 *                back, appends one SpkSgRecord per live entry to the pinned ring, moves the window
 *
 * Both are one block with one warp per entry. A control block is 128 words: the warp moves it
 * through shared memory, lane 0 does the scalar bookkeeping there, and a record is the 32 words
 * of one line, one per lane. All of it is integer logic, transcribed from
 * src/step_graph/glue.rs (`sg_begin`, `sg_end`), which is the definition; tests/m2_glue.rs
 * compares the two byte for byte.
 */
#include "common.cuh"

#include "sparkplug_m2.h"

namespace {

constexpr uint32_t kCtlWords = sizeof(SpkStepCtl) / 4;    /* 128 */
constexpr uint32_t kSlotWords = sizeof(SpkSlotView) / 4;  /* 72 */
constexpr uint32_t kMaxDrafts = 7;                        /* drafts a window holds besides the committed token */

static_assert(sizeof(SpkStepCtl) == 512 && sizeof(SpkSgRecord) == 128, "glue record sizes");

/* The window of a batch view a launch works on (glue.rs `batch_window`). */
struct Window {
  uint32_t first, live, size, flags;
};

__device__ __forceinline__ Window batch_window(const SpkBatchView* bv, uint32_t entries) {
  Window w;
  w.flags = bv->flags;
  w.first = min((w.flags >> SPK_BV_FIRST_SHIFT) & SPK_BV_FIRST_MASK, (uint32_t)SPK_MAX_BATCH - 1u);
  w.size = min(bv->batch_size, (uint32_t)SPK_MAX_BATCH);
  w.live = min(w.size > w.first ? w.size - w.first : 0u, entries);
  return w;
}

__global__ void __launch_bounds__(32 * SPK_SG_MAX_ENTRIES) k_sg_begin(SpkSgArgs a) {
  __shared__ __align__(8) uint32_t sc[SPK_SG_MAX_ENTRIES][kCtlWords];
  const uint32_t b = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const SpkBatchView* bv = a.batch;
  const Window win = batch_window(bv, a.entries);
  /* A padding entry repeats the window's first entry. */
  const uint32_t src = b < win.live ? win.first + b : win.first;
  uint32_t* w = sc[b];
  const uint32_t* in = (const uint32_t*)(bv->ctls + src);
  for (uint32_t i = lane; i < kCtlWords; i += 32u) w[i] = in[i];
  __syncwarp();
  if (lane == 0u) {
    SpkStepCtl* c = (SpkStepCtl*)w;
    /* glue.rs `fit_window`: trim, or pad with a repeat of the previous window token. */
    const uint32_t verify = min(a.verify, kMaxDrafts);
    const uint32_t have = min(min(c->k_drafts, kMaxDrafts), verify);
    for (uint32_t i = have; i < verify; i++) c->window_ids[1u + i] = c->window_ids[i];
    c->k_drafts = verify;
    c->rows = 1u + verify;
    c->batch_index = src;
    c->batch = bv;
    c->flags_in = b < win.live ? c->flags_in & ~SPK_CTL_IN_PADDING : c->flags_in | SPK_CTL_IN_PADDING;
  }
  __syncwarp();
  uint32_t* out = (uint32_t*)(a.ctls + b);
  for (uint32_t i = lane; i < kCtlWords; i += 32u) out[i] = w[i];
  const uint32_t* sin = (const uint32_t*)(bv->slot_table + bv->slot_ids[src]);
  uint32_t* sout = (uint32_t*)(a.entry_slots + b);
  for (uint32_t i = lane; i < kSlotWords; i += 32u) sout[i] = sin[i];
}

/* Word `i` of the record of control block `c` (glue.rs `record_of`). */
__device__ __forceinline__ uint32_t record_word(const SpkStepCtl* c, uint32_t i, unsigned long long seq, uint32_t batch_index) {
  switch (i) {
    case 0: return (uint32_t)seq;
    case 1: return (uint32_t)(seq >> 32);
    case 2: return (uint32_t)c->position;
    case 3: return (uint32_t)(c->position >> 32);
    case 4: return (uint32_t)c->context_len;
    case 5: return (uint32_t)(c->context_len >> 32);
    case 6: return c->slot_id;
    case 7: return batch_index;
    case 8: return c->n_emit;
    case 9: return c->n_acc;
    case 18: return c->flags_out;
    case 19: return c->ring_base;
    case 20: return c->commit_row;
    case 21: return c->rows;
    case 30: return c->active_routes;
    case 31: return 0u;
    default: return i < 18u ? c->emit_ids[i - 10u] : c->window_ids[i - 22u];
  }
}

static_assert(offsetof(SpkSgRecord, slot_id) == 24 && offsetof(SpkSgRecord, emit_ids) == 40 && offsetof(SpkSgRecord, flags_out) == 72 &&
                  offsetof(SpkSgRecord, next_rows) == 84 && offsetof(SpkSgRecord, next_window) == 88 && offsetof(SpkSgRecord, active_routes) == 120,
              "record_word follows SpkSgRecord");

__global__ void __launch_bounds__(32 * SPK_SG_MAX_ENTRIES) k_sg_end(SpkSgArgs a) {
  __shared__ __align__(8) uint32_t sc[SPK_SG_MAX_ENTRIES][kCtlWords];
  const uint32_t b = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  SpkBatchView* bv = a.batch;
  Window win = {0u, 1u, 1u, 0u};
  if (bv) win = batch_window(bv, a.entries);
  SpkStagingView* sv = (a.flags & SPK_SG_PUBLISH) ? a.staging : nullptr;
  unsigned long long wseq = 0ull;
  uint32_t records = 0u;
  uint32_t* ring = nullptr;
  if (sv) {
    wseq = sv->write_seq;
    records = sv->records;
    ring = (uint32_t*)sv->dev;
    if (records == 0u || ring == nullptr) sv = nullptr;
  }
  /* Every thread has read the window and the sequence number before thread 0 moves them. */
  __syncthreads();
  if (b < win.live) {
    uint32_t* w = sc[b];
    uint32_t* io = (uint32_t*)(a.ctls + b);
    for (uint32_t i = lane; i < kCtlWords; i += 32u) w[i] = io[i];
    __syncwarp();
    if (lane == 0u && (a.flags & SPK_SG_ADVANCE)) {
      /* glue.rs `advance_window`: the leading proposals, at most k, none after a stop. */
      SpkStepCtl* c = (SpkStepCtl*)w;
      const uint32_t k = min(a.k, kMaxDrafts);
      uint32_t n = 0u;
      if (!(c->flags_out & SPK_CTL_STOP_HIT)) {
        while (n < k && c->next_drafts[n] != SPK_NO_DRAFT) n++;
      }
      for (uint32_t i = 0; i < n; i++) c->window_ids[1u + i] = c->next_drafts[i];
      c->k_drafts = n;
      c->rows = 1u + n;
      for (uint32_t i = 0; i < 8u; i++) c->next_drafts[i] = SPK_NO_DRAFT;
    }
    __syncwarp();
    for (uint32_t i = lane; i < kCtlWords; i += 32u) io[i] = w[i];
    if (bv) {
      uint32_t* back = (uint32_t*)(bv->ctls + (win.first + b));
      for (uint32_t i = lane; i < kCtlWords; i += 32u) back[i] = w[i];
    }
    /* On overrun only the last writer to each ring slot publishes. The full
     * sequence advance still lets the host detect the missed records. */
    if (sv && win.live - b <= records) {
      const unsigned long long seq = wseq + b;
      uint32_t* rec = ring + (seq % records) * (sizeof(SpkSgRecord) / 4u);
      rec[lane] = record_word((const SpkStepCtl*)w, lane, seq, bv ? win.first + b : 0u);
    }
  }
  if (threadIdx.x == 0u) {
    if (sv) sv->write_seq = wseq + win.live;
    if (bv) {
      /* The next launch of this graph takes the next window; after the last one, the first again. */
      const uint32_t next = win.first + a.entries < win.size ? win.first + a.entries : 0u;
      bv->flags = (win.flags & ~((uint32_t)SPK_BV_FIRST_MASK << SPK_BV_FIRST_SHIFT)) | (next << SPK_BV_FIRST_SHIFT);
    }
  }
}

SpkStatus check(SpkRt* rt, const SpkSgArgs* a, const char* what) {
  SPK_REQUIRE(rt, a->ctls, "%s: null working control blocks", what);
  SPK_REQUIRE(rt, a->entries >= 1u && a->entries <= (uint32_t)SPK_SG_MAX_ENTRIES, "%s: %u entries (1..=%d)", what, a->entries, (int)SPK_SG_MAX_ENTRIES);
  SPK_REQUIRE(rt, a->k <= kMaxDrafts && a->verify <= kMaxDrafts, "%s: k = %u, verify = %u (at most %u drafts fit a window)", what, a->k, a->verify, kMaxDrafts);
  return SPK_OK;
}

}  // namespace

extern "C" SpkStatus spk_sg_begin(SpkRt* rt, const SpkSgArgs* a) {
  SPK_ARGS(rt, a, "sg_begin");
  SPK_TRY(check(rt, a, "sg_begin"));
  SPK_REQUIRE(rt, a->batch && a->entry_slots, "sg_begin: a batched graph needs the batch view and the working slot records");
  k_sg_begin<<<1, 32u * a->entries, 0, spk_stream(rt)>>>(*a);
  return spk_launched(rt, "sg_begin");
}

extern "C" SpkStatus spk_sg_end(SpkRt* rt, const SpkSgArgs* a) {
  SPK_ARGS(rt, a, "sg_end");
  SPK_TRY(check(rt, a, "sg_end"));
  SPK_REQUIRE(rt, a->batch || a->entries == 1u, "sg_end: the fast path has one entry");
  k_sg_end<<<1, 32u * a->entries, 0, spk_stream(rt)>>>(*a);
  return spk_launched(rt, "sg_end");
}

/* sizeof / offsetof as the kernel compiler sees them, in the order of
 * step_graph::glue::abi_layout(): per struct, its size and then its fields. */
#define SPK_M2_FIELD(T, f) (uint64_t) offsetof(T, f)
extern "C" const uint64_t spk_m2_abi_table[] = {
    sizeof(SpkSgArgs),
    SPK_M2_FIELD(SpkSgArgs, ctls),
    SPK_M2_FIELD(SpkSgArgs, batch),
    SPK_M2_FIELD(SpkSgArgs, entry_slots),
    SPK_M2_FIELD(SpkSgArgs, staging),
    SPK_M2_FIELD(SpkSgArgs, entries),
    SPK_M2_FIELD(SpkSgArgs, k),
    SPK_M2_FIELD(SpkSgArgs, verify),
    SPK_M2_FIELD(SpkSgArgs, flags),
    sizeof(SpkSgRecord),
    SPK_M2_FIELD(SpkSgRecord, seq),
    SPK_M2_FIELD(SpkSgRecord, position),
    SPK_M2_FIELD(SpkSgRecord, context_len),
    SPK_M2_FIELD(SpkSgRecord, slot_id),
    SPK_M2_FIELD(SpkSgRecord, batch_index),
    SPK_M2_FIELD(SpkSgRecord, n_emit),
    SPK_M2_FIELD(SpkSgRecord, n_acc),
    SPK_M2_FIELD(SpkSgRecord, emit_ids),
    SPK_M2_FIELD(SpkSgRecord, flags_out),
    SPK_M2_FIELD(SpkSgRecord, ring_base),
    SPK_M2_FIELD(SpkSgRecord, commit_row),
    SPK_M2_FIELD(SpkSgRecord, next_rows),
    SPK_M2_FIELD(SpkSgRecord, next_window),
    SPK_M2_FIELD(SpkSgRecord, active_routes),
    SPK_M2_FIELD(SpkSgRecord, reserved),
};
extern "C" const uint64_t spk_m2_abi_table_len = sizeof(spk_m2_abi_table) / sizeof(spk_m2_abi_table[0]);

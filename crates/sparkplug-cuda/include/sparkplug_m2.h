/* sparkplug_m2.h — the M2 additions to the C interface (ROADMAP.md §5 items 3, 3a, 3b, 7–10):
 * the step-graph glue and the entry points of levers L1–L4.
 *
 * Additive: sparkplug_cuda.h is unchanged, its 30 functions keep their meaning and the ABI version
 * stays 1. Everything here follows CUDA_KERNELS.md §1.2 — no host synchronisation, no allocation,
 * no host branch on device data, every pointer an engine-lifetime constant — so each launcher can
 * be captured into a step graph.
 *
 * Two structs are new (SpkSgArgs, SpkSgRecord). Their layout is asserted below and mirrored, with
 * the same numbers, by sparkplug-cuda/src/step_graph/glue.rs. Every other entry point takes the
 * argument struct of the launcher it stands in for, so a call site changes its function and
 * nothing else.
 *
 * docs/M2_STEPGRAPH_NOTES.md describes what each entry point does and how it was checked.
 */
#ifndef SPARKPLUG_M2_H
#define SPARKPLUG_M2_H

#include <stddef.h>

#include "sparkplug_cuda.h"

#ifdef __cplusplus
extern "C" {
#define SPK_M2_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SPK_M2_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

/* ---- step-graph glue (items 3, 3a, 3b) ---------------------------------------------------- */

/* A slot of next_drafts[] that holds no draft: the drafter cut its proposal there. */
#define SPK_NO_DRAFT 0xFFFFFFFFu

/* SpkSgArgs.flags. */
enum { SPK_SG_ADVANCE = 1u,   /* move next_drafts[] into the window: the next step's rows */
       SPK_SG_PUBLISH = 2u }; /* append one SpkSgRecord per live entry to the staging ring */

/* SpkBatchView.flags, bits 8..12: the first batch entry of the next launch's window. The host
 * writes 0 with the batch view; spk_sg_end moves it on by the graph's entries and back to 0 after
 * the last window, so a batch of more slots than the graph has entries (9..16 on the B = 8 graph)
 * is the same graph launched again, with nothing written in between. */
#define SPK_BV_FIRST_SHIFT 8
#define SPK_BV_FIRST_MASK 0x1Fu

/* SpkStepCtl.flags_in, bit 31: set by spk_sg_begin on the working block of a padding entry. A
 * padding entry repeats a live one on the same slot, which is harmless for a kernel whose state
 * writes are idempotent (K09, K11: same inputs, same bytes, same place); one whose writes are
 * not — the factor commit of L3 — skips them when the bit is set. */
#define SPK_CTL_IN_PADDING 0x80000000u

/* The staging buffer starts with its SpkStagingView; the record ring follows at this offset. */
#define SPK_SG_RING_OFFSET 128u

/* Largest batch of one graph: decode kernels take at most 8 rows per launch. */
enum { SPK_SG_MAX_ENTRIES = 8 };

/* Arguments of the two glue launchers. `ctls` and `entry_slots` are the working records a step
 * graph bakes into its kernels: entry b of the graph runs on ctls[b] and entry_slots[b].
 *
 * B = 1 fast path: batch == NULL, entries == 1 and ctls[0] is the slot's own control block, so
 * there is nothing to gather and no spk_sg_begin. Batched: the slots' control blocks live in
 * batch->ctls[], indexed by batch entry; spk_sg_begin loads the window [first, first + entries)
 * into the working records and spk_sg_end stores the live ones back. */
typedef struct SpkSgArgs {              /* 48 bytes */
  SpkStepCtl*         ctls;             /*   0  SpkStepCtl[entries], working */
  SpkBatchView*       batch;            /*   8  NULL = B = 1 fast path */
  SpkSlotView*        entry_slots;      /*  16  SpkSlotView[entries], working; may be NULL when batch is */
  SpkStagingView*     staging;          /*  24  NULL = nothing is published */
  uint32_t            entries;          /*  32  B of the graph: 1, 2, 4 or 8 */
  uint32_t            k;                /*  36  K: drafts the graph's drafter proposes per slot */
  uint32_t            verify;           /*  40  L: drafts the graph verifies per slot (rows = 1 + L) */
  uint32_t            flags;            /*  44  SPK_SG_* */
} SpkSgArgs;

/* One slot's result of one step, as the host reads it from pinned memory. */
typedef struct SpkSgRecord {            /* 128 bytes: one line */
  uint64_t seq;                         /*   0  index of the record since the ring was created */
  uint64_t position;                    /*   8  ctl.position after the step */
  uint64_t context_len;                 /*  16 */
  uint32_t slot_id;                     /*  24 */
  uint32_t batch_index;                 /*  28  entry in the batch view; 0 on the fast path */
  uint32_t n_emit;                      /*  32 */
  uint32_t n_acc;                       /*  36 */
  uint32_t emit_ids[8];                 /*  40 */
  uint32_t flags_out;                   /*  72 */
  uint32_t ring_base;                   /*  76 */
  uint32_t commit_row;                  /*  80 */
  uint32_t next_rows;                   /*  84  rows of the slot's next step: 1 + drafts in its window */
  uint32_t next_window[8];              /*  88  the slot's next window_ids[] */
  uint32_t active_routes;               /* 120 */
  uint32_t reserved;                    /* 124 */
} SpkSgRecord;

SPK_M2_ASSERT(sizeof(SpkSgArgs) == 48, "SpkSgArgs: size");
SPK_M2_ASSERT(offsetof(SpkSgArgs, batch) == 8, "SpkSgArgs.batch");
SPK_M2_ASSERT(offsetof(SpkSgArgs, entry_slots) == 16, "SpkSgArgs.entry_slots");
SPK_M2_ASSERT(offsetof(SpkSgArgs, staging) == 24, "SpkSgArgs.staging");
SPK_M2_ASSERT(offsetof(SpkSgArgs, entries) == 32, "SpkSgArgs.entries");
SPK_M2_ASSERT(offsetof(SpkSgArgs, k) == 36, "SpkSgArgs.k");
SPK_M2_ASSERT(offsetof(SpkSgArgs, verify) == 40, "SpkSgArgs.verify");
SPK_M2_ASSERT(offsetof(SpkSgArgs, flags) == 44, "SpkSgArgs.flags");
SPK_M2_ASSERT(sizeof(SpkSgRecord) == 128, "SpkSgRecord: size");
SPK_M2_ASSERT(offsetof(SpkSgRecord, position) == 8, "SpkSgRecord.position");
SPK_M2_ASSERT(offsetof(SpkSgRecord, context_len) == 16, "SpkSgRecord.context_len");
SPK_M2_ASSERT(offsetof(SpkSgRecord, slot_id) == 24, "SpkSgRecord.slot_id");
SPK_M2_ASSERT(offsetof(SpkSgRecord, batch_index) == 28, "SpkSgRecord.batch_index");
SPK_M2_ASSERT(offsetof(SpkSgRecord, n_emit) == 32, "SpkSgRecord.n_emit");
SPK_M2_ASSERT(offsetof(SpkSgRecord, n_acc) == 36, "SpkSgRecord.n_acc");
SPK_M2_ASSERT(offsetof(SpkSgRecord, emit_ids) == 40, "SpkSgRecord.emit_ids");
SPK_M2_ASSERT(offsetof(SpkSgRecord, flags_out) == 72, "SpkSgRecord.flags_out");
SPK_M2_ASSERT(offsetof(SpkSgRecord, ring_base) == 76, "SpkSgRecord.ring_base");
SPK_M2_ASSERT(offsetof(SpkSgRecord, commit_row) == 80, "SpkSgRecord.commit_row");
SPK_M2_ASSERT(offsetof(SpkSgRecord, next_rows) == 84, "SpkSgRecord.next_rows");
SPK_M2_ASSERT(offsetof(SpkSgRecord, next_window) == 88, "SpkSgRecord.next_window");
SPK_M2_ASSERT(offsetof(SpkSgRecord, active_routes) == 120, "SpkSgRecord.active_routes");
/* What the glue kernels rely on in sparkplug_cuda.h: they move these records as 32-bit words. */
SPK_M2_ASSERT(sizeof(SpkStepCtl) == 512 && sizeof(SpkSlotView) == 288 && sizeof(SpkStagingView) == 64, "glue record sizes");
SPK_M2_ASSERT(offsetof(SpkStagingView, write_seq) == 24 && offsetof(SpkStagingView, records) == 44, "SpkStagingView fields");

/* First launch of a batched graph. For each entry b < entries: loads the control block of batch
 * entry first + b (a padding entry repeats entry `first` and gets SPK_CTL_IN_PADDING), trims or
 * pads its window to `verify` drafts (a pad repeats the previous window token: a guess the
 * verification rejects or accepts like any other), sets batch_index and batch, and resolves the
 * entry's slot record from the slot table. The host launches a batched graph only with
 * 1 <= batch_size <= SPK_MAX_BATCH and slot ids inside the slot table. */
SpkStatus spk_sg_begin(SpkRt*, const SpkSgArgs*);

/* Last launch of a graph. For each live entry: with SPK_SG_ADVANCE, moves the leading drafts of
 * next_drafts[] (at most k, none after a stop) into window_ids[1..], sets k_drafts and rows for
 * the next step and refills next_drafts[] with SPK_NO_DRAFT; stores the block back to
 * batch->ctls[] when batched; with SPK_SG_PUBLISH, appends its SpkSgRecord to the staging ring
 * and advances write_seq. Padding entries are dropped. Batched, it then moves the batch window
 * on (SPK_BV_FIRST_*). */
SpkStatus spk_sg_end(SpkRt*, const SpkSgArgs*);

/* ---- L1: Q2 screen for the draft head (item 7) -------------------------------------------- */

/* SpkHeadArgs.reserved of a head call on the draft head. With SPK_HEAD_SCREEN in ops such a call
 * belongs to spk_m2_draft_head_screen (levers::sink routes it there). */
#define SPK_M2_HEAD_DRAFT 1u

enum { SPK_M2_SCREEN_ROWS = 4,            /* activation rows of one call */
       SPK_M2_SCREEN_BLOCKS = 64,         /* blocks of the screen kernel: one running maximum each */
       SPK_M2_SCREEN_LEVELS = 6,          /* margins tried: m, m/2, m/4, m/8, m/16, then 0 (ties of the best) */
       SPK_M2_SCREEN_CAP = 512,           /* largest `cap` */
       SPK_M2_SCREEN_MAX_VOCAB = 65536,   /* largest head: [65,536 × 4,096] */
       SPK_M2_SCREEN_MAX_D = 4096 };

/* The draft head (SpkHeadArgs.head = MTP_DRAFT_HEAD, INT4G32_T16 [V, D]) through a Q2G64 screen
 * built from it at load time (q2_codes, q2_params). Per row of activations: approximate logits of
 * all V rows; the candidates are the rows within `margin` of the best, the margin halving until at
 * most `cap` remain (if the ties of the best alone exceed `cap`, the lowest ids); their exact
 * INT4-g32 logits, the full head's numbers; the largest of those, ties to the lower id, mapped
 * through `shortlist` when given, into argmax_out[row].
 *
 *   ops          must contain SPK_HEAD_SCREEN and not SPK_HEAD_FULL; row_sel must be SPK_ROWS_ALL
 *   approx       f32 scratch: V logits per row at a pitch of V + SPK_M2_SCREEN_BLOCKS floats
 *   cand_ids     [rows, cap] candidates in increasing id; the entry after the last is SPK_NO_DRAFT
 *   cand_logits  [rows, cap] their exact logits
 *   ctl          optional; gets NUMERIC_FAULT on a non-finite exact logit or a row with no
 *                candidate (every approximate logit NaN), whose argmax_out is SPK_NO_DRAFT.
 *                cand_count[] is the trunk's and is not written.
 *   logits, min_rank are ignored.
 *
 * It never sets SCREEN_OVERFLOW: a draft the screen misses costs an accepted token, never a wrong
 * one, because the trunk verifies every draft. rows <= SPK_M2_SCREEN_ROWS, cap <= SPK_M2_SCREEN_CAP,
 * V <= SPK_M2_SCREEN_MAX_VOCAB in sixteens, D <= SPK_M2_SCREEN_MAX_D in sixty-fours. */
SpkStatus spk_m2_draft_head_screen(SpkRt*, const SpkHeadArgs*);

/* ---- L2: sparse-W2 copy of the drafter's experts (item 8) --------------------------------- */

/* SpkWeight.format of the copy. Per expert: [ W2ᵀ codes [n_mid, k_lat/2] | S2ᵀ [n_mid/32, k_lat] ],
 * E2M1 nibbles with the even latent in the low nibble and one E8M0 scale per (32 mid rows,
 * latent). sub_offsets[0], [1] are the two planes; n = n_mid, k = k_lat; stride_bytes one record. */
#define SPK_M2_FMT_MXFP4_W2T 0x113u

/* Largest n_mid: the kernel keeps a route's active mid rows in shared memory. */
enum { SPK_M2_W2_MAX_MID = 4096 };

/* The second stage of the MXFP4 experts read from the sparse-W2 copy: only the mid rows whose
 * activation is non-zero are loaded.
 *
 *   experts      the copy (format SPK_M2_FMT_MXFP4_W2T)
 *   h            FP16 [rows·top_k, n_mid], the first stage's output as K08 stores it (input)
 *   groups       the K05 Groups record
 *   y            f32 [rows·top_k, k_lat] (required; zeros for a slot without a route)
 *   out, latent_norm_weight, eps   the slot reduction and latent RMSNorm, unless flags bit 0
 *   a, chunk_rows, clamp           not used
 *
 * A route's sum runs over its active mid rows in increasing order, one FP32 addition each: the
 * order of the reference K08 over all rows, whose skipped terms are zeros. rows <= 16,
 * top_k <= 64, n_mid <= SPK_M2_W2_MAX_MID. */
SpkStatus spk_m2_mxfp4_w2_sparse(SpkRt*, const SpkExpertArgs*);

/* ---- L3: factor commit of the GDP state ring (item 9) ------------------------------------- */

enum { SPK_GDP_FACTOR_COMMIT = 1u };  /* SpkGdpDecodeArgs.flags bit 0 */

/* K09 with factor commit. Row 0 stores its full state in ring entry base + 1 as K09 does. A later
 * row r stores, at the start of each head's share of entry base + 1 + r, the factors of its
 * update — k̂[nh][dk] | v'[nh][dv] | e, nh·(dk + dv) + 1 floats — and its conv window in full.
 *
 * The state a step starts from is the full entry ring_base − commit_row with the factors of the
 * commit_row entries after it applied in order: the multiplications and fused multiply-adds of
 * the original update, on the same values, in the same order — bit-identical to the state K09
 * would have stored. ctl->commit_row is therefore an input here: it is what K14 left, and a host
 * that installs a full state at ring_base (prefill, restore) must leave it 0.
 *
 * Every ring load precedes every ring store (with 4 entries and K = 2 the destinations are the
 * sources), and an entry whose control block carries SPK_CTL_IN_PADDING stores nothing: its
 * sources were overwritten by the live entry it repeats.
 *
 * Unsupported when a head's factors do not fit its share of an entry (nh·(dk + dv) + 1 > dv·dk)
 * or rows > 8. The ring size lives in device memory, out of the launcher's reach under the
 * capture rules, so the device checks it: a step with rows > ring_entries − 1, or a commit_row
 * the ring cannot hold, stores nothing and raises NUMERIC_FAULT in ctl->flags_out (the CPU
 * definition, which can read the slot record, reports these as errors instead). */
SpkStatus spk_m2_gdp_decode_factor(SpkRt*, const SpkGdpDecodeArgs*);

/* Writes the full state after a row of the last factor-commit step: row `reserved − 1`, or the
 * commit row when `reserved` is 0. `out` is the mixer's record in the destination (recurrent
 * state, then conv window); NULL means in place, into the ring entry at ctl->ring_base, legal for
 * the commit row only — the host then sets commit_row to 0, once every mixer of the slot is done.
 * Uses ctl, slot, ring_offset, heads, key_dim, value_dim and householder; everything else is
 * ignored. On the device a row past the commit row, or NULL `out` for any other row, stores
 * nothing and raises NUMERIC_FAULT (the same device-side checks as above). */
SpkStatus spk_m2_gdp_materialize(SpkRt*, const SpkGdpDecodeArgs*);

/* ---- L4: launch fusion (item 10) ---------------------------------------------------------- */

/* Fused entry points. Each stands for a run of launchers the step program emits back to back and
 * produces exactly what that run produces; docs/M2_STEPGRAPH_NOTES.md §6 says which kernels sit
 * behind each today.
 *
 *   router_latent      K05 router_topk, then K03 latent_down on the same input row
 *   dsa_select         K11 dsa_append, K03 wq_b, K11 dsa_index_topk (ops must be APPEND | TOPK)
 *   experts_latent_up  K06 / K08 routed experts with their reduction and norm, then K03 latent_up
 */
SpkStatus spk_m2_router_latent(SpkRt*, const SpkRouterArgs*, const SpkLinearArgs*);
SpkStatus spk_m2_dsa_select(SpkRt*, const SpkDsaIndexArgs*, const SpkLinearArgs*);
SpkStatus spk_m2_experts_latent_up(SpkRt*, const SpkExpertArgs*, const SpkLinearArgs*);

/* ---- K14: the sampler's weights --------------------------------------------------------- */

/* weights[i] = the weight K14 gives logits[i] at `temperature` (> 0) when `best` is the largest
 * logit: sampler::weight on the device, f64 per logit. K14 draws by comparing sums of these
 * weights with the host's bit for bit (k14_sample.cu), so the test of that claim reads them here
 * rather than inferring them from tokens. Not part of a step. */
SpkStatus spk_m2_sample_weights(SpkRt*, const float* logits, double* weights, uint32_t n, float temperature, float best);

/* sizeof / offsetof of the two structs above as the kernel compiler sees them, in the order of
 * step_graph::glue::abi_layout(): per struct, its size and then its fields. */
extern const uint64_t spk_m2_abi_table[];
extern const uint64_t spk_m2_abi_table_len;

#ifdef __cplusplus
}
#endif
#endif /* SPARKPLUG_M2_H */

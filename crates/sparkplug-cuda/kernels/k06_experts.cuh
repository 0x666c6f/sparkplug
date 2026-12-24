/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): W25's codebook and the lookup in it.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k06_experts.cuh — what k06_experts.cu (K06, K07 and K08) and k06_batch.cu (K06 over the rows of
 * several slots) share: a stage's parameters, how the launchers read their arguments, and how W25
 * codes become FP16. */
#ifndef SPARKPLUG_K06_EXPERTS_CUH
#define SPARKPLUG_K06_EXPERTS_CUH
#include "common.cuh"
#include "sparkplug_columns.h"

#ifndef SPK_L2HINT_K06
#define SPK_L2HINT_K06 (SPK_L2_HINTS ? 2 : 0) /* spk_ld_weight: the code and scale lines of the line and batch kernels (common.cuh); G-L2, M2_NOTES.md §9 */
#endif
#define K06_LDW(ptr) spk_ld_weight<SPK_L2HINT_K06>(ptr, l2_policy)

namespace {

/* X_MXFP4_S2: records of format 22, an MXFP4 record each and behind it its scales once more, packed (ADR-013 §4.2). */
enum { X_W25 = 0, X_MXFP4 = 1, X_MXFP4_S2 = 2 };

constexpr uint32_t kAbsent = 0x7FC5A17Eu; /* a NaN payload no computation produces */

struct ExpP {
  const uint8_t* rec;      /* expert records */
  uint64_t stride;         /* bytes per record */
  uint64_t off_codes, off_scales; /* this stage's matrix inside a record */
  const uint16_t* x;       /* FP16 input rows: a [rows, K] (W1) or h [rows·top_k, K] (W2) */
  /* The Groups record's arrays, resolved by the launcher (see the note on spk_groups_view). */
  const int32_t* g_size;
  const int32_t* g_expert;
  const int32_t* g_count;
  const int32_t* g_token;
  const int32_t* g_slot;
  const float* g_weight;
  uint16_t* h;             /* FP16 [rows·top_k, n_mid] */
  float* y;                /* f32 [rows·top_k, k_lat] */
  uint64_t wht_mask;
  float clamp;
  uint32_t n, k;           /* this stage's matrix: output rows, input columns */
  uint32_t k_lat;          /* row length of y */
  uint32_t rows, top_k;
  uint32_t slots;          /* capacity of the record's route arrays */
  uint32_t n_experts, maxg;
  uint32_t* next;          /* the line and batch kernels: the stage's queue (its next item), 0 when the grid starts … */
  uint32_t* other;         /* … and the other stage's, which the grid sets back to 0 */
};

__device__ __forceinline__ uint32_t w25_pair(uint32_t two_codes) { return __byte_perm(0xB73FBE0Bu, 0x3E0B373Fu, two_codes * 0x22u + 0x1010u); }

/* The A fragment of one MMA from W25 code words of two output rows (w0: the lane's row in the upper
 * half of A, w1: in the lower): the u-th of the words' four, against their column pairs u and 4 + u. */
__device__ __forceinline__ void w25_fragment(uint32_t a[4], uint32_t w0, uint32_t w1, uint32_t u) {
  const uint32_t s0 = w0 >> (2u * u), s1 = w1 >> (2u * u);
  a[0] = w25_pair(s0 & 0x0303u);
  a[1] = w25_pair(s1 & 0x0303u);
  a[2] = w25_pair((s0 >> 16) & 0x0303u);
  a[3] = w25_pair((s1 >> 16) & 0x0303u);
}

/* The two stages of a call, its arguments checked. */
template <int FMT>
SpkStatus expert_stages(SpkRt* rt, const SpkExpertArgs* a, const char* what, ExpP& p1, ExpP& p2) {
  const SpkWeight& w = a->experts;
  const uint32_t nm = w.n, kl = w.k;
  constexpr uint32_t format = FMT == X_W25 ? (uint32_t)SPK_FMT_W25Q2 : FMT == X_MXFP4 ? (uint32_t)SPK_FMT_MXFP4 : (uint32_t)SPK_FMT_MXFP4_S2;
  SPK_REQUIRE(rt, w.format == format, "%s: expert format %u", what, w.format);
  SPK_REQUIRE(rt, w.dev && a->a && a->groups && a->rows > 0 && a->top_k > 0 && a->top_k <= 32u, "%s: null experts, input or groups, or an empty window", what);
  const uint32_t grp = FMT == X_W25 ? 64u : 32u;
  SPK_REQUIRE(rt, nm > 0 && kl > 0 && nm % grp == 0 && kl % grp == 0, "%s: expert geometry [%u, %u] is not a multiple of %u", what, nm, kl, grp);
  uint64_t so[4], record;
  if (FMT == X_W25) {
    const uint64_t w1 = (uint64_t)nm * kl / 4u, s1 = (uint64_t)nm * (kl / 64u) * 2u, s2 = (uint64_t)kl * (nm / 64u) * 2u;
    so[0] = 0, so[1] = w1, so[2] = w1 + s1, so[3] = w1 + s1 + w1, record = w1 + s1 + w1 + s2;
  } else {
    const uint64_t w1 = (uint64_t)nm * kl / 2u, s1 = (uint64_t)nm * (kl / 32u), s2 = (uint64_t)kl * (nm / 32u);
    so[0] = 0, so[1] = w1, so[2] = w1 + s1, so[3] = w1 + s1 + w1, record = w1 + s1 + w1 + s2;
  }
  if (FMT == X_MXFP4_S2) { /* then a word a row of W1, a base and 32 bytes of deltas a row of W2, and zeros up to a page */
    SPK_REQUIRE(rt, w.aux == record, "%s: the S2 region of a record is at %llu, not at %llu", what, (unsigned long long)w.aux, (unsigned long long)record);
    record = (record + 8ull * nm + 33ull * kl + 4095u) / 4096u * 4096u;
  }
  SPK_REQUIRE(rt, w.stride_bytes == record && w.bytes % record == 0, "%s: expert record size does not match the geometry", what);
  if (((uintptr_t)w.dev | record | so[1] | so[2] | so[3]) & 3u) return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: expert records are not 4-byte aligned", what);
  SPK_REQUIRE(rt, a->h && a->y, "%s: the CUDA expert kernels need the h and y scratch buffers", what);
  if ((((uintptr_t)a->a | (uintptr_t)a->h) & 3u) || ((uintptr_t)a->y & 7u)) /* a kernel reads and writes them by pairs */
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: the input and h must be 4-byte aligned, y 8-byte aligned", what);
  const bool norm = (a->flags & 1u) == 0;
  SPK_REQUIRE(rt, !norm || (a->out && a->latent_norm_weight), "%s: null output or norm weight", what);
  SPK_REQUIRE(rt, !spk_by_column(w) || (nm == 4096u && kl == 768u && ((uintptr_t)w.dev & 127u) == 0), "%s: these experts cannot have W2 by column", what);
  SPK_REQUIRE(rt, kl <= 8192u, "%s: latent width %u exceeds the reduction's shared memory", what, kl);

  ExpP p;
  p.rec = (const uint8_t*)w.dev;
  p.stride = record;
  const SpkGroupsView gv = spk_groups_view(a->groups, (uint32_t)(w.bytes / record), a->rows, a->top_k);
  p.g_size = gv.size;
  p.g_expert = gv.expert;
  p.g_count = gv.count;
  p.g_token = gv.token;
  p.g_slot = gv.slot;
  p.g_weight = gv.weight;
  p.slots = gv.slots;
  p.h = (uint16_t*)a->h;
  p.y = (float*)a->y;
  p.wht_mask = w.aux;
  p.clamp = a->clamp == 0.0f ? 16.0f : a->clamp;
  p.k_lat = kl;
  p.rows = a->rows;
  p.top_k = a->top_k;
  p.n_experts = (uint32_t)(w.bytes / record);
  p.maxg = p.n_experts < a->rows * a->top_k ? p.n_experts : a->rows * a->top_k;

  uint32_t* queue = (uint32_t*)((char*)rt->expert_next + (rt->lane ? 2u * SPK_EXPERT_NEXT_BYTES : 0u));
  p1 = p2 = p;
  p1.next = p2.other = queue;
  p2.next = p1.other = queue + SPK_EXPERT_NEXT_BYTES / 4u;
  p1.n = nm, p1.k = kl, p1.off_codes = so[0], p1.off_scales = so[1], p1.x = (const uint16_t*)a->a;
  p2.n = kl, p2.k = nm, p2.off_codes = so[2], p2.off_scales = so[3], p2.x = (const uint16_t*)a->h;
  return SPK_OK;
}

}  // namespace

/* K08 over the rows of a prefill pass (k08_prefill.cu), for MXFP4 experts of [4096, 768]: whether it takes a call,
 * whatever its rows, and the call. The bits are those of `k_expert<X_MXFP4, ·, 4>`. */
bool spk_mxfp4_prefill_takes(const SpkExpertArgs* a);
SpkStatus spk_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs* a);

/* W1 of K08 over the rows of a step (k08_batch.cu): whether it takes a call whose records are line-aligned, and
 * the stage. The bits are those of `k_expert_line<X_MXFP4, 1, ·, 1>`. */
bool spk_mxfp4_batch_takes(const SpkExpertArgs* a);
SpkStatus spk_mxfp4_batch_w1(SpkRt* rt, const SpkExpertArgs* a);

/* K06 over the rows of several slots (k06_batch.cu): whether it takes a call whose records are
 * line-aligned, and its two stages. */
bool spk_expert_batch_takes(const SpkExpertArgs* a);
SpkStatus spk_expert_batch(SpkRt* rt, const SpkExpertArgs* a);

/* K07 with h in a ring (k07_ring.cu), for W25 experts of [4096, 768]: the slots of h it needs, 8,192 bytes
 * each; whether it takes a call, by its experts and by the room in its h (chunk_rows · top_k slots); the call.
 * `state`: SPK_EXPERT_RING_BYTES of device memory that are zero between launches. */
uint32_t spk_expert_ring_slots();
bool spk_expert_ring_takes(const SpkExpertArgs* a);
SpkStatus spk_expert_ring(SpkRt* rt, const SpkExpertArgs* a, void* state);

#endif

/* K01 embed_gather — token ids → embedding rows → the initial wide residual (CUDA_KERNELS.md K01).
 *
 * One block column per 2,048 elements of a row, one block row per token; each thread moves eight
 * BF16 elements with one 16-byte load and up to four 16-byte stores (three streams and the plain
 * copy). Rows are gathered, so the loads are the only uncoalesced traffic of the step.
 */
#include "common.cuh"

namespace {

struct EmbedP {
  const uint8_t* ids;    /* the id of row 0; row r's is `stride` bytes · r further on, plus r · step */
  const uint8_t* ctl;    /* without ids: the control blocks, row r reading window_ids[r % entry_rows] of entry r / entry_rows */
  const uint16_t* table; /* BF16 [vocab, d] */
  uint16_t* streams;     /* BF16 [rows, 3, d] or NULL */
  uint16_t* plain;       /* BF16 [rows, d] or NULL */
  uint32_t vocab, d, stride, step, entry_rows;
};

__global__ void __launch_bounds__(256) k_embed_gather(EmbedP p) {
  spk_pdl_entry();
  const uint32_t r = blockIdx.y, d = p.d;
  uint32_t id;
  if (p.ids) {
    id = *(const uint32_t*)(p.ids + (uint64_t)r * p.stride) + r * p.step;
  } else {
    const uint32_t e = r / p.entry_rows;
    id = ((const SpkStepCtl*)(p.ctl + (uint64_t)e * sizeof(SpkStepCtl)))->window_ids[r - e * p.entry_rows];
  }
  uint16_t* const streams = p.streams;
  uint16_t* const plain = p.plain;
  const bool ok = id < p.vocab;   /* the engine validates ids; an invalid one yields a zero row */
  const uint16_t* src = p.table + (uint64_t)id * d;
  const uint32_t first = blockIdx.x * 2048u + threadIdx.x * 8u;
  if ((d & 7u) == 0) {
    if (first >= d) return;
    const uint4 v = ok ? *(const uint4*)(src + first) : make_uint4(0, 0, 0, 0);
    if (streams) {
      uint16_t* s = streams + (uint64_t)r * 3u * d + first;
      *(uint4*)s = v;
      *(uint4*)(s + d) = v;
      *(uint4*)(s + 2u * d) = v;
    }
    if (plain) *(uint4*)(plain + (uint64_t)r * d + first) = v;
    return;
  }
  for (uint32_t i = first; i < first + 8u && i < d; i++) {
    const uint16_t v = ok ? src[i] : (uint16_t)0;
    if (streams) {
      uint16_t* s = streams + (uint64_t)r * 3u * d + i;
      s[0] = v;
      s[d] = v;
      s[2u * d] = v;
    }
    if (plain) plain[(uint64_t)r * d + i] = v;
  }
}

}  // namespace

extern "C" SpkStatus spk_k_embed_gather(SpkRt* rt, const SpkEmbedGatherArgs* a) {
  SPK_ARGS(rt, a, "K01");
  SPK_REQUIRE(rt, a->table.format == SPK_FMT_RAW_BF16 && a->table.k == a->d_model && a->table.dev, "K01: the embedding table must be RAW_BF16 [V, d_model]");
  SPK_REQUIRE(rt, a->rows > 0 && a->d_model > 0, "K01: empty window");
  const uint32_t er = a->entry_rows ? a->entry_rows : a->rows;
  SPK_REQUIRE(rt, a->ids || (a->ctl && er <= 8 && a->rows % er == 0), "K01: whole windows of at most 8 rows (window_ids)");
  if (!a->streams && !a->plain) return SPK_OK;
  const dim3 grid((a->d_model + 2047u) / 2048u, a->rows);
  EmbedP p;
  p.ids = (const uint8_t*)a->ids;
  p.ctl = (const uint8_t*)a->ctl;
  p.table = (const uint16_t*)a->table.dev;
  p.streams = (uint16_t*)a->streams;
  p.plain = (uint16_t*)a->plain;
  p.vocab = a->table.n;
  p.d = a->d_model;
  p.stride = a->ids_stride ? a->ids_stride : 4u;
  p.step = a->id_step;
  p.entry_rows = er;
  SPK_REQUIRE(rt, p.stride % 4u == 0, "K01: ids_stride %u is not a multiple of 4", p.stride);
  SPK_REQUIRE(rt, p.d % 8u != 0 || (((uintptr_t)p.table | (uintptr_t)p.streams | (uintptr_t)p.plain) & 15u) == 0,
              "K01: the table, the streams and plain must be 16-byte aligned");
  spk_launch(rt, k_embed_gather, grid, 256, 0, p);
  return spk_launched(rt, "K01 embed_gather");
}

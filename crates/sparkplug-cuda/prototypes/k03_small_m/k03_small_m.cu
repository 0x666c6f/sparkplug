/* k03_small_m.cu — K03 for a small MXFP8 matrix and few rows: K cut finer, inside a block and across blocks.
 *
 * PROTOTYPE: compiled and tested on the CPU only, never run. Not part of the build. See ../README.md.
 *
 * Production's k_linear_decode gives a block four tiles × ksplit <= 8 column ranges. A matrix of 32
 * tiles then has 256 warps, and a warp is served one line per ~190 ns (M1_NOTES.md §5.2): `dsa.indexer.wq_b`,
 * [512 × 3072], streams at 80 GB/s. Three ideas of NVIDIA/cuda-rust's kernels for narrow products
 * (cutile-kernels tileir/gemm_narrow_nt.rs and gemm_split_k.rs, commit 42786cc) fit there; none of
 * their code is used:
 *
 *   in-block K reduction    a block is one tile, its warps are up to 32 column slices, and their
 *                           sums meet in shared memory
 *   split K, no atomics     more slices than a block has warps: each block writes a slice of FP32
 *                           partial sums that no other block touches, and a second launch adds the
 *                           slices in their order
 *   stagger                 tiles start at different places of K
 *
 * cuda-rust's `stagger` rotates the panels a block *adds*, so a result depends on which block made it.
 * Here a rotation moves only the requests: the groups in flight are asked for in rotated order and
 * added in the order of the record. A row's bits are a function of its activations, the matrix and
 * (slices, parts), whatever the window, the grid, `split` or `stagger` (G-X1).
 *
 * Two things of k_linear_decode are gone, and with them its first barrier: a warp has its slice of
 * the activations to itself and loads it straight into its B fragments, and an E4M3 code becomes an
 * FP16 by moving its bits instead of through a table. */
#include "k03_linear.cuh"
#include "k03_small_m.h"

namespace {

constexpr uint32_t kFlight = 4; /* 32-column groups whose loads are in flight together */

struct SmallP {
  LinP l;
  float* scratch; /* null: a block does all parts and the epilogue */
  uint32_t slices, parts, per, stagger; /* per: parts a block does */
};

/* Two E4M3 codes, in bytes 0 and 2, as an FP16 pair divided by 256: the exponent biases are 7 and 15, and
 * a subnormal m · 2^-9 lands on FP16's subnormal m · 2^-17. NaN (0x7F) gets the exponent 31. */
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  const uint32_t m = v & 0x007F007Fu;
  return (m << 7) | ((v & 0x00800080u) << 8) | (((m + 0x00010001u) & 0x00800080u) << 7);
}

__global__ void __launch_bounds__(1024, 1) k_small_rows(SmallP p) {
  extern __shared__ float part[]; /* [slice of the block][lane][4] */
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nthreads = blockDim.x;
  const uint32_t mb = lane >> 2, tq = lane & 3u, M = p.l.m, G = p.l.k / 32u;
  const uint32_t tile = blockIdx.x, slice = blockIdx.y * p.per * p.slices + warp, KS = p.slices * p.parts;
  const uint32_t g0 = slice * G / KS, g1 = (slice + 1u) * G / KS, rot = (tile * p.stagger) % kFlight;
  const uint8_t* w = p.l.w + (uint64_t)tile * p.l.stride;
  const uint32_t* x = nullptr; /* the lane's column of the B fragments, tq words into activation row mb */
  uint32_t row0 = 0;
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K03>();
  float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t gb = g0; gb < g1 || gb == g0; gb += kFlight) {
    const uint32_t q = gb < g1 ? min(kFlight, g1 - gb) : 0u;
    uint32_t aw[kFlight][2][2], xw[kFlight][4];
    GroupScale<W_MXFP8> s[kFlight];
    /* Groups rot … 3 first, then 0 … rot − 1; each has its own registers, so nothing is indexed. */
#pragma unroll
    for (uint32_t turn = 0; turn < 2u; turn++) {
#pragma unroll
      for (uint32_t j = 0; j < kFlight; j++) {
        if (j < q && (j < rot) == (turn == 1u)) {
          load_a_raw<W_MXFP8>(aw[j][0], w, 2u * (gb + j), lane, p.l.k, l2_policy);
          load_a_raw<W_MXFP8>(aw[j][1], w, 2u * (gb + j) + 1u, lane, p.l.k, l2_policy);
          s[j].load(w, G, gb + j, mb);
        }
      }
    }
    if (gb == g0) { /* the first weights are on their way; now the kernel before has to be done */
      spk_pdl_entry();
      row0 = first_row(p.l);
      x = (const uint32_t*)(p.l.x + (uint64_t)(row0 + (mb < M ? mb : 0u)) * p.l.k) + tq;
    }
#pragma unroll
    for (uint32_t j = 0; j < kFlight; j++) {
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++) xw[j][i] = j < q && mb < M ? __ldg(x + (gb + j) * 16u + 4u * i) : 0u;
    }
#pragma unroll
    for (uint32_t j = 0; j < kFlight; j++) {
      if (j >= q) break;
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (uint32_t h = 0; h < 2u; h++) {
        const uint32_t *r = aw[j][h], b[2] = {bf16x2_to_f16x2(xw[j][2u * h]), bf16x2_to_f16x2(xw[j][2u * h + 1u])};
        const uint32_t a[4] = {e4m3x2_to_f16x2(__byte_perm(r[0], 0u, 0x4140u)), e4m3x2_to_f16x2(__byte_perm(r[0], 0u, 0x4342u)),
                               e4m3x2_to_f16x2(__byte_perm(r[1], 0u, 0x4140u)), e4m3x2_to_f16x2(__byte_perm(r[1], 0u, 0x4342u))};
        mma_m16n8k16(c, a, b);
      }
      tot[0] = fmaf(s[j].s_lo, c[0] * 256.0f, tot[0]);
      tot[1] = fmaf(s[j].s_lo, c[1] * 256.0f, tot[1]);
      tot[2] = fmaf(s[j].s_hi, c[2] * 256.0f, tot[2]);
      tot[3] = fmaf(s[j].s_hi, c[3] * 256.0f, tot[3]);
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) part[tid * 4u + i] = tot[i];
  __syncthreads();
  /* Tile row r of activation row m is in lane 4 (r % 8) + m / 2, slot 2 (r / 8) + m % 2 of every slice. */
  for (uint32_t idx = tid; idx < M * 16u; idx += nthreads) {
    const uint32_t m = idx >> 4, r = idx & 15u, n = tile * 16u + r;
    const float* src = part + (4u * (r & 7u) + (m >> 1)) * 4u + 2u * (r >> 3) + (m & 1u);
    float v = 0.0f;
    for (uint32_t q = 0; q < p.per; q++) {
      float u = 0.0f;
      for (uint32_t i = 0; i < p.slices; i++) u += src[(q * p.slices + i) * 128u];
      v += u;
    }
    if (p.scratch) {
      p.scratch[((uint64_t)blockIdx.y * M + m) * p.l.n + n] = v;
    } else {
      store_out(p.l, row0 + m, n, v);
    }
  }
}

/* 64 outputs of M rows a block: the parts, in order, then the epilogue. */
__global__ void __launch_bounds__(256) k_small_finish(SmallP p) {
  spk_pdl_entry();
  __shared__ float red[512];
  const uint32_t tid = threadIdx.x, M = p.l.m, n0 = blockIdx.x * 64u;
  for (uint32_t idx = tid; idx < M * 64u; idx += 256u) {
    const uint32_t m = idx >> 6, n = n0 + (idx & 63u);
    float v = 0.0f;
    if (n < p.l.n)
      for (uint32_t q = 0; q < p.parts; q++) v += __ldg(p.scratch + ((uint64_t)q * M + m) * p.l.n + n);
    red[idx] = v;
  }
  __syncthreads();
  finish_block(p.l, red, M, first_row(p.l), n0, tid, 256u);
}

}  // namespace

extern "C" SpkStatus spk_small_linear(SpkRt* rt, const SpkLinearArgs* a, const SpkSmallCut* c) {
  SPK_ARGS(rt, a, "small linear");
  const SpkWeight& w = a->w;
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, c && w.dev && a->x && a->y, "small linear: null weight, input, output or cut");
  SPK_REQUIRE(rt, w.format == SPK_FMT_MXFP8_T16 && w.n > 0 && w.n % 16u == 0 && w.k > 0 && w.k % 32u == 0 && w.stride_bytes >= (uint64_t)(w.k / 32u) * 528u,
              "small linear: not an MXFP8_T16 matrix: format %u [%u, %u]", w.format, w.n, w.k);
  SPK_REQUIRE(rt, a->rows >= 1u && a->rows <= 8u && (!commit || a->ctl), "small linear: %u rows", a->rows);
  SPK_REQUIRE(rt, a->epilogue <= SPK_EPI_HALF && (a->epilogue != SPK_EPI_ADD_BF16 || a->add), "small linear: epilogue %u", a->epilogue);
  SPK_REQUIRE(rt, a->epilogue != SPK_EPI_WHT64_HALF || (c->split && w.n % 64u == 0), "small linear: the WHT64 epilogue needs the second launch and N a multiple of 64");
  const uint32_t per = c->split ? 1u : c->parts;
  SPK_REQUIRE(rt, c->slices >= 1u && c->parts >= 1u && c->slices <= 32u && per <= 32u / c->slices && c->parts <= w.k / 32u / c->slices,
              "small linear: %u slices of %u parts over %u groups", c->slices, c->parts, w.k / 32u);
  SPK_REQUIRE(rt, !c->split || c->scratch, "small linear: split without scratch");
  SmallP p;
  p.l = linear_params(a);
  p.l.m = commit ? 1u : a->rows;
  p.scratch = c->split ? (float*)c->scratch : nullptr;
  p.slices = c->slices, p.parts = c->parts, p.per = per, p.stagger = c->stagger;
  const uint32_t threads = 32u * p.slices * per;
  spk_launch(rt, k_small_rows, dim3(w.n / 16u, c->split ? c->parts : 1u), threads, threads * 16u, p);
  SPK_TRY(spk_launched(rt, "small linear"));
  if (!c->split) return SPK_OK;
  spk_launch(rt, k_small_finish, (w.n + 63u) / 64u, 256, 0, p);
  return spk_launched(rt, "small linear finish");
}

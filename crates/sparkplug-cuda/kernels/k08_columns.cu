/* SPDX-License-Identifier: Apache-2.0 */

/* k08_columns.cu — the W2 stage of K08 over experts whose W2 is stored by column, and the kernels that store it so
 * when a model is loaded.
 *
 * W1 of an MXFP4 expert ends in a clamped ReLU², and nine tenths of the 4,096 values it leaves in h are zero. A
 * column of W2 whose h is zero adds nothing to y = (W2 · h) · w · 4, but the records hold W2 by row, 256 columns of
 * one output to a line, so no line can be left out. Stored by column, one can: a column's 768 codes are three lines
 * that are read only if its h is not zero.
 *
 *   W2's codes   [4096 columns][768 outputs] E2M1, 384 bytes a column, where its rows were
 *   W2's scales  the plane below, where the E8M0 plane was: 2 bits an exponent, 25 KB in place of 98 KB. A row whose
 *                128 exponents span more than 3 ("far") keeps them as bytes in a list, and 256 rows with many of
 *                those are kept as bytes altogether
 *
 * Both take the room they had, so a record keeps its size and its offsets, and W1 is as it was.
 *
 * Bits. y is the y of the kernels that read W2 by row, bit for bit. Three things make it so:
 *   - the sums are taken in the same tree. O_LINE is the order of k_expert_line (a step of up to kDraftRows rows): half
 *     groups of 16 columns {32g + 8t + 4u + i}, 8 chains of groups, chain g mod 8. O_TILE is the order of k_expert: half
 *     groups of 16 consecutive columns, 4 chains of 32 consecutive groups. A group's sum is two chained MMAs either way
 *   - an MMA of m16n8k16 returns the same bits wherever among its 16 K positions the products stand, and products
 *     that are zero change none. That is a property of the device and nowhere specified: tests/columns.rs holds it
 *   - a group without an active column adds +0 to a sum that is never −0
 *
 * So the 16 K positions of an MMA need not be the 16 columns of a half group. They are the active columns of up to
 * eight half groups, one of each chain: a "pack". Column j of B is chain j's: it has the h of its own columns and
 * zeros elsewhere. An MMA then does the work of eight and reads what is not zero.
 *
 * In a long pass of a prefill an expert has so many routes that few columns are zero in all of them. That has a kernel of
 * its own, k_w2_columns_gemm, which reads every column once for many routes.
 *
 * Nothing here knows the zeros in advance: the lists of active columns are made from h. */
#include "k06_experts.cuh"

namespace {

/* What a block may ask for. The limit belongs to the kernel and not to a launch: one that followed the size of each call
 * would let a second thread lower it between this one's limit and its launch. */
constexpr uint32_t kColSmemLimit = 98304u;

constexpr uint32_t kMid = 4096u, kLat = 768u, kGroups = kMid / 32u; /* the geometry: W2 is [kLat, kMid] */
constexpr uint32_t kColBytes = kLat / 2u;                          /* a column's codes */
constexpr uint32_t kCodes = kMid * kColBytes, kScales = kLat * kGroups, kW2 = kCodes + kScales, kRecord = 2u * kW2;

/* The plane of the scales: a part for each of three tiles of 256 outputs. */
constexpr uint32_t kTile = 256u, kPart = kTile * kGroups;
constexpr uint32_t kDeltas = kGroups * kTile / 4u;  /* 2 bits an exponent, [128 groups][64 bytes], from byte 0 */
constexpr uint32_t kBaseAt = kDeltas;               /* u8 [256]: the least exponent of a row; kFar in a far one */
constexpr uint32_t kFarNoAt = kBaseAt + kTile;      /* u8 [256]: a far row's place in the list */
constexpr uint32_t kMarkAt = kFarNoAt + kTile;      /* u8 [128]: kFar, which is no exponent here */
constexpr uint32_t kFarAt = kMarkAt + kGroups;      /* u8 [kFarRows][128]: the list */
constexpr uint32_t kFarRows = (kPart - kFarAt) / kGroups, kFar = 255u, kSpan = 3u;
/* A part with more far rows than this is "crowded": u8 [256][128], the exponents as they were but by tile. */
#ifndef SPK_K08_CROWDED
#define SPK_K08_CROWDED 24
#endif
constexpr uint32_t kCrowded = SPK_K08_CROWDED;
static_assert(3u * kPart == kScales && kFarRows == 187u && kCrowded <= kFarRows && kRecord == 3342336u, "the plane fits where the E8M0 plane was");

enum { O_LINE = 0, O_TILE = 1 };

constexpr uint32_t kOut = 64u;             /* outputs of a warp: half a byte each, so a word of a column a lane */
constexpr uint32_t kWarps = kTile / kOut;  /* warps of a block, whose item is a tile */
constexpr uint32_t kPack = 16u;            /* columns of a pack: the K of an MMA */

/* The FP16 pair of two E2M1 codes, the low nibble in the low half: one instruction of sm_121a. nvcc makes code for plain
 * sm_121 too, which has none; there it is fp4_pair of k06_experts.cu. */
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t byte) {
  uint32_t v;
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1210
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(v) : "r"(byte));
#else
  v = __byte_perm(0x3E3C3800u, 0x46444240u, ((byte & 7u) << 4) | ((byte & 0x70u) << 8)) | ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
#endif
  return v;
}

__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, uint32_t i) { return (w[i >> 2] >> (8u * (i & 3u))) & 255u; }

/* An item is a tile of 256 outputs of one route (O_LINE) or of two (O_TILE), whatever their experts are; a warp takes
 * 64 of them. A step is eight groups, one of each chain and route: 256 columns, a lane eight.
 *
 * First the block lists the active columns of every half step, by the order of their groups, as packs of 16 that no
 * group straddles, and asks L2 for their lines. An entry is the column's h (upper half), the route (bit 12) and the
 * column; 0 is a place without one. Then each warp walks the packs. A lane has four of a pack's columns and of each a
 * word, eight outputs: four MMAs take the warp's 64. Its loads are AH packs ahead. The last pack of a step closes the
 * groups: sum · scale into the lane's 16 accumulators, eight outputs in two chains.
 *
 * CROWDED is for tensors that have crowded tiles. They are rare, and to ask for them makes the kernel 13 to 15 % slower
 * in windows of more than 16 rows.
 *
 * Shared, 4-byte words: list[HALVES][8][16] | order[HALVES·8] | part[4][8][64] | deltas[R][128][16] | far exponents
 * [128 threads][STEPS / 2] | take | pre[maxg + 1] | packs[HALVES], bytes. */
template <int ORD, uint32_t AH, bool CROWDED>
__global__ void __launch_bounds__(kWarps * 32u) k_w2_columns(ExpP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  constexpr uint32_t STEPS = ORD == O_LINE ? 16u : 32u, HALVES = 2u * STEPS, R = ORD == O_LINE ? 1u : 2u;
  constexpr uint32_t THREADS = kWarps * 32u, SUBS = kLat / kTile;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  uint32_t* list = smem;
  uint32_t* order = list + HALVES * 8u * kPack;
  float* part = (float*)(order + HALVES * 8u) + warp * 8u * kOut; /* the warp's */
  uint8_t* deltas = (uint8_t*)(order + HALVES * 8u) + kWarps * 8u * kOut * 4u;
  uint16_t* far_e = (uint16_t*)(deltas + R * kDeltas) + tid * STEPS; /* the thread's */
  uint8_t* packs = deltas + R * kDeltas + THREADS * STEPS * 2u;
  uint32_t* take = (uint32_t*)(packs + HALVES);
  uint32_t* pre = take + 1;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  /* Items come from the stage's queue if the W1 stage before this one has left it at zero: k_expert_line and
   * k_expert_mxfp4_gemm do. k_expert has none. Behind it `next` is null, and the items are dealt out. */
  const bool queue = ORD == O_LINE || p.next != nullptr;
  if (tid == 0) {
    uint32_t entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[gi] = entries;
      entries += min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
    }
    pre[size] = entries;
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = queue ? atomicAdd(p.next, 1u) : blockIdx.x;
  }
  __syncthreads();
  const uint32_t entries = pre[size], total = (entries + R - 1u) / R * SUBS;

  /* Group of the lane's columns, or of its chain 2·tq + z, in a step. */
  auto column_group = [&](uint32_t i) { return ORD == O_LINE ? i * 8u + q : (q & 3u) * 32u + i; };
  auto chain_group = [&](uint32_t z, uint32_t i) { return ORD == O_LINE ? i * 8u + 2u * tq + z : ((2u * tq + z) & 3u) * 32u + i; };

  for (uint32_t item = take[0]; item < total; item = take[0]) {
    uint32_t nx = item + gridDim.x; /* thread 0: the item after this one */
    const uint32_t ent0 = item / SUBS * R, tile = item % SUBS, out0 = tile * kTile + warp * kOut;
    const uint8_t* rec[R]; /* W2 of the routes' experts */
    const uint16_t* h[R];
    uint32_t live = 0u, slot[R];
#pragma unroll
    for (uint32_t r = 0; r < R; r++) {
      const uint32_t ent = ent0 + r;
      rec[r] = p.rec;
      h[r] = p.x;
      slot[r] = 0u;
      if (ent >= entries) continue;
      uint32_t gi = 0, hi = size; /* pre[gi] ≤ ent < pre[hi] */
      while (hi - gi > 1u) {
        const uint32_t mid = (gi + hi) / 2u;
        if (pre[mid] <= ent) {
          gi = mid;
        } else {
          hi = mid;
        }
      }
      const uint32_t e = (uint32_t)p.g_expert[gi], t = (uint32_t)p.g_token[ent], s = (uint32_t)p.g_slot[ent];
      if (e >= p.n_experts || t >= p.rows || s >= p.top_k) continue;
      live |= 1u << r;
      slot[r] = t * p.top_k + s;
      rec[r] = p.rec + (uint64_t)e * p.stride;
      h[r] = p.x + (uint64_t)slot[r] * kMid;
    }
    if (live) {
      const uint32_t rl = ORD == O_LINE ? 0u : q >> 2;  /* the route of the lane's columns … */
      const uint32_t rc = ORD == O_LINE ? 0u : tq >> 1; /* … and of its chains */

      /* Everything that does not wait for the lists: the lane's h, its share of the deltas, its outputs' bases. */
      constexpr uint32_t MS = STEPS / kWarps, MD = R * kDeltas / 16u / THREADS;
      uint4 hs[MS], ds[MD];
#pragma unroll
      for (uint32_t k = 0; k < MS; k++) {
        hs[k] = make_uint4(0u, 0u, 0u, 0u);
        if ((live >> rl) & 1u) hs[k] = *(const uint4*)(h[rl] + column_group(warp + k * kWarps) * 32u + 8u * tq);
      }
#pragma unroll
      for (uint32_t k = 0; k < MD; k++) {
        const uint32_t at = tid + k * THREADS, n = kDeltas / 16u;
        ds[k] = __ldg((const uint4*)(rec[at / n] + p.off_scales + tile * kPart) + at % n);
      }
      const uint32_t first = warp * kOut + q * 8u; /* the lane's outputs in the tile */
      const uint8_t* plane = rec[rc] + p.off_scales + tile * kPart;
      const unsigned long long b8 = __ldg((const unsigned long long*)(plane + kBaseAt + first)), f8 = __ldg((const unsigned long long*)(plane + kFarNoAt + first));
      const bool crowded = CROWDED && __ldg(plane + kMarkAt) != kFar;
      const uint32_t base[2] = {(uint32_t)b8, (uint32_t)(b8 >> 32)}, far_no[2] = {(uint32_t)f8, (uint32_t)(f8 >> 32)};

      /* The lists, a warp every fourth step. */
#pragma unroll
      for (uint32_t k = 0; k < MS; k++) {
        const uint32_t i = warp + k * kWarps, col0 = column_group(i) * 32u + 8u * tq;
        const uint32_t w[4] = {hs[k].x, hs[k].y, hs[k].z, hs[k].w};
        uint32_t act = 0u;
#pragma unroll
        for (uint32_t b = 0; b < 4u; b++) {
          if (w[b] & 0x7FFFu) act |= 1u << (2u * b);
          if (w[b] & 0x7FFF0000u) act |= 2u << (2u * b);
        }
        const uint8_t* line = rec[rl] + p.off_codes + tile * (kTile / 2u) + (uint64_t)(col0 * kColBytes);
#pragma unroll
        for (uint32_t b = 0; b < 8u; b++)
          if ((act >> b) & 1u) asm volatile("prefetch.global.L2 [%0];" ::"l"(line + b * kColBytes));
#pragma unroll
        for (uint32_t u = 0; u < 2u; u++) {
          /* the lane's columns in this half: four of the eight, or all or none */
          const uint32_t mine = act & (ORD == O_LINE ? 15u << (4u * u) : (tq >> 1) == u ? 255u : 0u);
          const uint32_t n = (uint32_t)__popc(mine);
          uint32_t digit[4]; /* the lanes' n, a bit each */
#pragma unroll
          for (uint32_t d = 0; d < 4u; d++) digit[d] = ORD == O_LINE && d == 3u ? 0u : __ballot_sync(0xFFFFFFFFu, (n >> d) & 1u);
          auto count = [&](uint32_t lanes) {
            uint32_t c = 0u;
#pragma unroll
            for (uint32_t d = 0; d < (ORD == O_LINE ? 3u : 4u); d++) c += (uint32_t)__popc(digit[d] & lanes) << d;
            return c;
          };
          const uint32_t all = count(0xFFFFFFFFu), before = (1u << lane) - 1u;
          uint32_t at = count(before), np = all ? 1u : 0u;
          if (all > kPack) {
            uint32_t pk = 0u, fill = 0u, place = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; j++) {
              const uint32_t nj = count(15u << (4u * j));
              if (fill + nj > kPack) {
                pk++;
                fill = 0u;
              }
              if (j == q) place = pk * kPack + fill;
              fill += nj;
            }
            at = place + count(before & (15u << (4u * q)));
            np = pk + 1u;
          }
          uint32_t* to = list + (2u * i + u) * 8u * kPack;
          for (uint32_t z = lane; z < np * kPack; z += 32u) to[z] = 0u;
          __syncwarp();
#pragma unroll
          for (uint32_t b = ORD == O_LINE ? 4u * u : 0u; b < (ORD == O_LINE ? 4u * u + 4u : 8u); b++)
            if ((mine >> b) & 1u) to[at++] = (b & 1u ? w[b >> 1] & 0xFFFF0000u : w[b >> 1] << 16) | rl << 12 | (col0 + b);
          if (lane == 0u) packs[2u * i + u] = (uint8_t)np;
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < MD; k++) ((uint4*)deltas)[tid + k * THREADS] = ds[k];

      /* Far outputs. The exponents of a lane's first are staged; one with a second reads them as it goes. */
      uint32_t fm = 0u;
#pragma unroll
      for (uint32_t o = 0; o < 8u; o++) fm |= (uint32_t)(!crowded && byte_of(base, o) == kFar) << o;
      const bool far = __any_sync(0xFFFFFFFFu, crowded || fm != 0u);
      auto far_row = [&](uint32_t o) { return plane + kFarAt + byte_of(far_no, o) * kGroups; };
      if (crowded) {
#pragma unroll
        for (uint32_t o = 0; o < 8u; o++) asm volatile("prefetch.global.L2 [%0];" ::"l"(plane + (first + o) * kGroups));
      }
      if (fm) {
        const uint8_t* row = far_row((uint32_t)__ffs(fm) - 1u);
        for (uint32_t i = 0; i < STEPS; i += 4u) {
          uint32_t v[4];
#pragma unroll
          for (uint32_t d = 0; d < 4u; d++) v[d] = (uint32_t)__ldg(row + chain_group(0u, i + d)) | (uint32_t)__ldg(row + chain_group(1u, i + d)) << 8;
#pragma unroll
          for (uint32_t d = 0; d < 4u; d++) far_e[i + d] = (uint16_t)v[d];
        }
      }
      __syncthreads();

      /* The packs of all half steps in a row; bit 15 marks a step's last. */
      uint32_t np4[HALVES / 4u], n_packs = 0u;
#pragma unroll
      for (uint32_t k = 0; k < HALVES / 4u; k++) {
        np4[k] = ((const uint32_t*)packs)[k];
        n_packs += (np4[k] * 0x01010101u) >> 24;
      }
      if (tid < HALVES) {
        uint32_t at = 0u;
#pragma unroll
        for (uint32_t k = 0; k < HALVES / 4u; k++) at += ((np4[k] & (k < tid / 4u ? 0xFFFFFFFFu : k == tid / 4u ? (1u << (8u * (tid & 3u))) - 1u : 0u)) * 0x01010101u) >> 24;
        const uint32_t np = byte_of(np4, tid);
        const bool closes = (tid & 1u) || byte_of(np4, tid | 1u) == 0u;
        for (uint32_t k = 0; k < np; k++) order[at + k] = tid << 3 | k | (closes && k + 1u == np ? 0x8000u : 0u);
      }
      __syncthreads();

      struct Pack {
        uint32_t b[2], w[4], ends; /* the fragment of B, the lane's words of its four columns, 1 + the step it is the last of */
      } f[AH + 1u];
      const uint8_t* c0 = rec[0] + p.off_codes + out0 / 2u + q * 4u; /* the lane's word of column 0, by route */
      const uint8_t* c1 = rec[R - 1u] + p.off_codes + out0 / 2u + q * 4u;
      auto fetch = [&](uint32_t k, Pack& x) {
        if (k >= n_packs) return;
        const uint32_t od = order[k];
        const unsigned long long* at = (const unsigned long long*)(list + (od & 0x7FFFu) * kPack);
        const unsigned long long lo = at[tq], hi = at[tq + 4u];
        const uint32_t e[4] = {(uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32)};
        auto h_of = [&](uint32_t v) { return ((v >> (ORD == O_LINE ? 5u : 10u)) & 7u) == q ? v : 0u; }; /* bits 5–7: g mod 8; 10–12: route, chain */
#pragma unroll
        for (uint32_t z = 0; z < 2u; z++) x.b[z] = __byte_perm(h_of(e[2u * z]), h_of(e[2u * z + 1u]), 0x7632u);
#pragma unroll
        for (uint32_t z = 0; z < 4u; z++) {
          const uint8_t* c = ORD == O_LINE || !(e[z] & 4096u) ? c0 : c1;
          x.w[z] = 0u;
          if (e[z]) x.w[z] = __ldg((const uint32_t*)(c + (uint64_t)((e[z] & 4095u) * kColBytes)));
        }
        x.ends = od & 0x8000u ? ((od >> 4) & 31u) + 1u : 0u;
      };
      float acc[4][4], c[4][4]; /* outputs m and 4 + m of the lane's eight, each in its two chains */
#pragma unroll
      for (uint32_t m = 0; m < 16u; m++) acc[m >> 2][m & 3u] = c[m >> 2][m & 3u] = 0.0f;
      auto work = [&](const Pack& x) {
        /* Two columns' codes of one output make a byte: the even outputs' of a word, and the odd ones'. */
        uint32_t pair[2][2];
#pragma unroll
        for (uint32_t z = 0; z < 2u; z++) {
          const uint32_t w0 = x.w[2u * z], w1 = x.w[2u * z + 1u];
          pair[z][0] = (w0 & 0x0F0F0F0Fu) | ((w1 << 4) & 0xF0F0F0F0u);
          pair[z][1] = ((w0 >> 4) & 0x0F0F0F0Fu) | (w1 & 0xF0F0F0F0u);
        }
        auto code = [&](uint32_t z, uint32_t o) { return e2m1_pair(pair[z][o & 1u] >> (8u * (o >> 1))); };
#pragma unroll
        for (uint32_t m = 0; m < 4u; m++) {
          const uint32_t a[4] = {code(0u, m), code(0u, 4u + m), code(1u, m), code(1u, 4u + m)};
          mma_m16n8k16(c[m], a, x.b);
        }
        if (!x.ends) return;
        const uint32_t i = x.ends - 1u;
        uint32_t e[2][2]; /* the exponents of the lane's outputs in its two chains, a byte each */
#pragma unroll
        for (uint32_t z = 0; z < 2u; z++) {
          const uint32_t g = chain_group(z, i);
          const uint32_t d8 = ((const uint16_t*)(deltas + rc * kDeltas + g * (kTile / 4u)))[warp * 8u + q];
#pragma unroll
          for (uint32_t v = 0; v < 2u; v++) {
            uint32_t d = (d8 >> (8u * v)) & 255u; /* four deltas, spread to four bytes */
            d = (d | d << 12) & 0x000F000Fu;
            d = (d | d << 6) & 0x03030303u;
            e[z][v] = base[v] + d;
          }
          if (far && crowded) {
            uint32_t ex[8];
#pragma unroll
            for (uint32_t o = 0; o < 8u; o++) ex[o] = __ldg(plane + (first + o) * kGroups + g);
#pragma unroll
            for (uint32_t v = 0; v < 2u; v++) e[z][v] = ex[4u * v] | ex[4u * v + 1u] << 8 | ex[4u * v + 2u] << 16 | ex[4u * v + 3u] << 24;
          } else if (far) {
            for (uint32_t m = fm; m; m &= m - 1u) {
              const uint32_t o = (uint32_t)__ffs(m) - 1u, sh = 8u * (o & 3u);
              const uint32_t ex = m == fm ? (far_e[i] >> (8u * z)) & 255u : __ldg(far_row(o) + g);
              e[z][o >> 2] = (e[z][o >> 2] & ~(255u << sh)) | ex << sh;
            }
          }
        }
        /* E8M0 as FP32: no exponent is 0 or 255 (k_columns_scales). */
        auto scale = [&](uint32_t z, uint32_t o) {
          const uint32_t v = e[z][o >> 2], b = o & 3u;
          return __uint_as_float((b == 3u ? v >> 1 : v << (23u - 8u * b)) & 0x7F800000u);
        };
#pragma unroll
        for (uint32_t m = 0; m < 4u; m++) {
#pragma unroll
          for (uint32_t z = 0; z < 4u; z++) {
            acc[m][z] += scale(z & 1u, m + 4u * (z >> 1)) * c[m][z];
            c[m][z] = 0.0f;
          }
        }
      };
      /* A pack stays in the buffer it was loaded into, and the loop is unrolled over the buffers: a move to another
       * would wait for the loads. */
#pragma unroll
      for (uint32_t d = 0; d < AH; d++) fetch(d, f[d]);
      for (uint32_t k = 0; k < n_packs; k += AH + 1u) {
#pragma unroll
        for (uint32_t d = 0; d <= AH; d++) {
          if (k + d >= n_packs) break;
          fetch(k + d + AH, f[(d + AH) % (AH + 1u)]);
          work(f[d]);
        }
      }
      if (queue && tid == 0) nx = atomicAdd(p.next, 1u); /* on its way during the epilogue */

#pragma unroll
      for (uint32_t m = 0; m < 4u; m++)
#pragma unroll
        for (uint32_t z = 0; z < 4u; z++) part[(2u * tq + (z & 1u)) * kOut + q * 8u + m + 4u * (z >> 1)] = acc[m][z];
      __syncwarp();
#pragma unroll
      for (uint32_t o = lane; o < kOut; o += 32u) {
        float s[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) s[j] = part[j * kOut + o];
        if constexpr (ORD == O_LINE) { /* as the lanes of a warp are summed in k_expert_line */
          const float v = ((s[0] + s[1]) + (s[4] + s[5])) + ((s[2] + s[3]) + (s[6] + s[7]));
          p.y[(uint64_t)slot[0] * kLat + out0 + o] = v * p.g_weight[ent0] * 4.0f;
        } else {
#pragma unroll
          for (uint32_t r = 0; r < R; r++) {
            const float v = ((s[4u * r] + s[4u * r + 1u]) + s[4u * r + 2u]) + s[4u * r + 3u];
            if ((live >> r) & 1u) p.y[(uint64_t)slot[r] * kLat + out0 + o] = v * p.g_weight[ent0 + r] * 4.0f;
          }
        }
      }
    } else if (queue && tid == 0) {
      nx = atomicAdd(p.next, 1u);
    }
    __syncthreads();
    if (tid == 0) take[0] = nx;
    __syncthreads();
  }
}

template <int ORD, uint32_t AH, bool CROWDED>
SpkStatus launch_columns(SpkRt* rt, const ExpP& p, bool dependent) {
  constexpr uint32_t STEPS = ORD == O_LINE ? 16u : 32u, HALVES = 2u * STEPS, R = ORD == O_LINE ? 1u : 2u, THREADS = kWarps * 32u;
  constexpr auto kernel = k_w2_columns<ORD, AH, CROWDED>;
  const uint32_t smem = 4u * (HALVES * 8u * kPack + HALVES * 8u + kWarps * 8u * kOut + p.maxg + 2u) + R * kDeltas + THREADS * STEPS * 2u + HALVES;
  SPK_CUDA(rt, cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kColSmemLimit));
  int per_sm = 0;
  SPK_CUDA(rt, cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, (int)THREADS, smem));
  const uint64_t worst = ((uint64_t)p.rows * p.top_k + R - 1u) / R * (kLat / kTile), cap = (uint64_t)rt->sm_count * (uint32_t)(per_sm > 0 ? per_sm : 1);
  spk_launch_as(rt, dependent, kernel, (uint32_t)(worst < cap ? worst : cap), THREADS, smem, p);
  return spk_launched(rt, "expert W2 columns");
}

/* ---- the rows of a prefill pass ------------------------------------------------------------------ */

/* More rows than this have the kernel below, and fewer the one above, which leaves out what is zero. On the GB10 the two
 * take the same time at about 600 rows. */
constexpr uint32_t kPassRows = 600u;

/* W2 by column as a blocked GEMM, with the bits of O_TILE. A long pass gives an expert so many routes that hardly a
 * column is zero in all of them. So this kernel leaves nothing out: like k_expert_mxfp4_gemm (k08_prefill.cu), which reads
 * W2 by row, it reads a record's lines once for many routes, and its blocks take their items from the stage's queue.
 *
 * An item is 256 outputs, a line of every column, of up to 64 routes of an expert. A warp has 64 of the outputs and two
 * batches of eight routes: a lane's word of a column holds eight outputs, two for each of four MMAs, and a scale group is
 * two MMAs chained from zero. The columns pass through a window of 256.
 *
 * Shared, 4-byte words: cs[4][KW / 4][32] codes | xs[8][KW / 8][32] h, a batch each | ss[KW / 32][64] exponents, bytes |
 * rix[64] | ctl[4] | pre[2 · (maxg + 1)]. At the end of an item part[W][8][68], the sums, is where cs and xs were. */
struct Pass {
  static constexpr uint32_t W = 16u, NB = 2u, KW = 128u; /* warps; batches of a warp; columns of a window (double-buffered: 2 * 128 = 256) */
  static constexpr uint32_t Batches = W / 4u * NB, Routes = Batches * 8u, Subs = kLat / kTile, Grp = KW / 32u;
  static constexpr uint32_t Cs = KW * 32u, Xs = Routes * KW / 2u, Ss = Grp * 64u, Buf = Cs + Xs + Ss, Row = 68u, Part = W * 8u * Row;
  static constexpr uint32_t Area = 2u * Buf > Part ? 2u * Buf : Part;
  static uint32_t smem(uint32_t maxg) { return 4u * (Area + Routes + 4u + 2u * (maxg + 1u)); }
  static_assert(1024u % KW == 0 && Routes % W == 0 && KW % (W * 4u) == 0 && KW == 128u && Ss * 2u == W * 32u, "the maps of k_w2_columns_gemm");
};

__global__ void __launch_bounds__(Pass::W * 32u, 1) k_w2_columns_gemm(ExpP p) {
  using M = Pass;
  constexpr uint32_t W = M::W, NB = M::NB, KW = M::KW;
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, q = lane >> 2, tq = lane & 3u;
  const uint32_t ow = warp & 3u, set = warp >> 2; /* the warp's outputs 64·ow …, its batches NB·set … */
  uint32_t *rix = smem + M::Area, *ctl = rix + M::Routes, *pre = ctl + 4u;
  float* part = (float*)smem + warp * 8u * M::Row;
  const uint32_t size = min((uint32_t)max(p.g_size[0], 0), p.maxg);
  if (tid == 0) {
    /* Items and entries before each group; a group of c routes is ceil(c / Routes) chunks. */
    uint32_t items = 0, entries = 0;
    for (uint32_t gi = 0; gi < size; gi++) {
      pre[2u * gi] = items;
      pre[2u * gi + 1u] = entries;
      const uint32_t c = min((uint32_t)max(p.g_count[gi], 0), p.slots - entries);
      items += (c + M::Routes - 1u) / M::Routes * M::Subs;
      entries += c;
    }
    pre[2u * size] = items;
    pre[2u * size + 1u] = entries;
    if (blockIdx.x == 0u) *p.other = 0u;
    ctl[0] = atomicAdd(p.next, 1u);
  }
  __syncthreads();
  const uint32_t total = pre[2u * size];
  auto group_of = [&](uint32_t item) {
    uint32_t gi = 0, hi = size; /* pre[2·gi] ≤ item < pre[2·hi] */
    while (hi - gi > 1u) {
      const uint32_t mid = (gi + hi) / 2u;
      if (pre[2u * mid] <= item) {
        gi = mid;
      } else {
        hi = mid;
      }
    }
    return gi;
  };
  auto ask = [](const void* line) { asm volatile("prefetch.global.L2 [%0];" ::"l"(line)); };
  /* The code lines of a window into L2. */
  auto ahead = [&](const uint8_t* codes, uint32_t w) {
#pragma unroll
    for (uint32_t c = tid; c < KW; c += W * 32u) ask(codes + (uint64_t)((w * KW + c) * kColBytes));
  };

  for (uint32_t item = ctl[0]; item < total;) {
    const uint32_t gi = group_of(item);
    const uint32_t local = item - pre[2u * gi], chunk = local / M::Subs, tile = local % M::Subs;
    const uint32_t ent0 = pre[2u * gi + 1u] + chunk * M::Routes;
    const uint32_t cnt = min(M::Routes, pre[2u * gi + 3u] - ent0), staged = (cnt + 7u) & ~7u;
    const uint32_t e = (uint32_t)p.g_expert[gi];
    __syncthreads();                              /* everyone has its item */
    if (tid == 0) ctl[0] = atomicAdd(p.next, 1u); /* on its way during this one */
    if (e >= p.n_experts) {
      __syncthreads();
      item = ctl[0];
      continue;
    }
    const uint8_t* rec = p.rec + (uint64_t)e * p.stride;
    const uint8_t *codes = rec + p.off_codes + tile * (kTile / 2u), *plane = rec + p.off_scales + tile * kPart;
    if (tid < kDeltas / 128u) ask(plane + tid * 128u);

    if (tid < M::Routes) {
      uint32_t at = ~0u;
      if (tid < cnt) {
        const uint32_t t = (uint32_t)p.g_token[ent0 + tid], s = (uint32_t)p.g_slot[ent0 + tid];
        if (t < p.rows && s < p.top_k) at = t * p.top_k + s;
      }
      rix[tid] = at;
    }
    /* The exponents a thread unpacks a window (first 256 threads: 4 groups * 64 quads). */
    const uint32_t four = tid % 64u;
    const uint32_t base = __ldg((const uint32_t*)(plane + kBaseAt) + four), far_no = __ldg((const uint32_t*)(plane + kFarNoAt) + four);
    const bool crowded = __ldg(plane + kMarkAt) != kFar;
    uint32_t fm = crowded ? 15u : 0u;
#pragma unroll
    for (uint32_t o = 0; o < 4u; o++) fm |= (uint32_t)(((base >> (8u * o)) & 255u) == kFar) << o;
    __syncthreads(); /* rix[] visible for window 0 issue */

    float tot[NB][4][4], sum[NB][4][4]; /* a range's sums (outputs m and 4 + m of the lane's eight, routes 2tq and 2tq + 1), and those before it */
#pragma unroll
    for (uint32_t j = 0; j < NB * 16u; j++) tot[j >> 4][(j >> 2) & 3u][j & 3u] = 0.0f;
    const bool live = set * NB * 8u < cnt;
    constexpr uint32_t nw = kMid / KW;

    auto issue = [&](uint32_t w) {
      uint32_t* bbase = smem + (w & 1u) * M::Buf;
      uint32_t *csb = bbase, *xsb = bbase + M::Cs, *ssb = xsb + M::Xs;
      const uint32_t k0 = w * KW;
#pragma unroll
      for (uint32_t i = 0; i < KW / (W * 4u); i++) {
        const uint32_t c = i * W * 4u + warp * 4u + (lane >> 3), j = lane & 7u; /* column c of the window, sixteenth byte 16·j of its line */
        cp_async16(csb + ((((j >> 1) * (KW / 4u) + ((c >> 3) << 1 | (c & 1u))) * 4u + ((c >> 1) & 3u)) * 2u + (j & 1u)) * 4u, codes + (uint64_t)((k0 + c) * kColBytes) + j * 16u);
      }
      /* 64 routes * 16 chunks of 16 bytes (128 FP16 cols) = 1,024 copies across 512 threads: 2 copies per thread. */
#pragma unroll
      for (uint32_t i = 0; i < M::Routes / (W * 2u); i++) {
        const uint32_t r = i * (W * 2u) + warp * 2u + (lane >> 4), ch = lane & 15u;
        if (r >= staged) break;
        const uint32_t at = rix[r];
        const bool ok = at != ~0u;
        cp_async16z(xsb + (((r >> 3) * (KW / 8u) + ch) * 8u + (r & 7u)) * 4u, p.x + (uint64_t)(ok ? at : 0u) * kMid + k0 + ch * 8u, ok ? 16u : 0u);
      }
      if (tid < M::Ss) {
        const uint32_t group = k0 / 32u + tid / 64u;
        uint32_t d = __ldg(plane + group * (kTile / 4u) + four); /* four deltas, spread to four bytes */
        d = (d | d << 12) & 0x000F000Fu;
        d = (d | d << 6) & 0x03030303u;
        uint32_t four_ex = base + d;
        for (uint32_t m = fm; m; m &= m - 1u) {
          const uint32_t o = (uint32_t)__ffs(m) - 1u;
          const uint8_t* row = plane + (crowded ? four * 4u + o : kFarAt / kGroups + ((far_no >> (8u * o)) & 255u)) * kGroups;
          four_ex = (four_ex & ~(255u << (8u * o))) | (uint32_t)__ldg(row + group) << (8u * o);
        }
        ssb[tid] = four_ex;
      }
    };

    issue(0u);
    cp_commit();
    for (uint32_t w = 0; w < nw; w++) {
      const uint32_t k0 = w * KW;
      cp_wait<0>();
      __syncthreads();
      if (w + 1u < nw) {
        issue(w + 1u);
        cp_commit();
      }
      if (w + 2u < nw) ahead(codes, w + 2u);
      if (w == nw - 2u && ctl[0] < total) { /* the first lines of the item after this one */
        const uint32_t gn = group_of(ctl[0]), en = (uint32_t)p.g_expert[gn];
        if (en < p.n_experts) ahead(p.rec + (uint64_t)en * p.stride + p.off_codes + (ctl[0] - pre[2u * gn]) % M::Subs * (kTile / 2u), 0u);
      }
      if (live) {
        const uint32_t* bbase = smem + (w & 1u) * M::Buf;
        const uint32_t *csb = bbase, *xsb = bbase + M::Cs, *ssb = xsb + M::Xs;
        const uint32_t* cw = csb + ow * 8u * KW + tq * 8u + q;
#pragma unroll 1
        for (uint32_t g = 0; g < M::Grp; g++) {
          uint32_t pair[4][2]; /* two columns' codes of one output make a byte: the even outputs' of a word, and the odd ones' */
#pragma unroll
          for (uint32_t z = 0; z < 4u; z++) {
            const uint32_t w0 = cw[(g * 8u + 2u * z) * 32u], w1 = cw[(g * 8u + 2u * z + 1u) * 32u];
            pair[z][0] = (w0 & 0x0F0F0F0Fu) | ((w1 << 4) & 0xF0F0F0F0u);
            pair[z][1] = ((w0 >> 4) & 0x0F0F0F0Fu) | (w1 & 0xF0F0F0F0u);
          }
          auto code = [&](uint32_t z, uint32_t o) { return e2m1_pair(pair[z][o & 1u] >> (8u * (o >> 1))); };
          uint32_t x[NB][2][2];
#pragma unroll
          for (uint32_t b = 0; b < NB; b++) {
            const uint32_t* xw = xsb + ((set * NB + b) * (KW / 8u) + g * 4u) * 32u + lane;
#pragma unroll
            for (uint32_t z = 0; z < 4u; z++) x[b][z >> 1][z & 1u] = xw[z * 32u];
          }
          const uint32_t* ew = ssb + g * 64u + ow * 16u + q * 2u;
          const uint32_t ex[2] = {ew[0], ew[1]};
          /* E8M0 as FP32: no exponent is 0 or 255 (k_columns_scales). */
          auto scale = [&](uint32_t o) {
            const uint32_t v = ex[o >> 2], b = o & 3u;
            return __uint_as_float((b == 3u ? v >> 1 : v << (23u - 8u * b)) & 0x7F800000u);
          };
#pragma unroll
          for (uint32_t m = 0; m < 4u; m++) {
            const uint32_t a0[4] = {code(0u, m), code(0u, 4u + m), code(1u, m), code(1u, 4u + m)};
            const uint32_t a1[4] = {code(2u, m), code(2u, 4u + m), code(3u, m), code(3u, 4u + m)};
            const float lo = scale(m), up = scale(4u + m);
#pragma unroll
            for (uint32_t b = 0; b < NB; b++) {
              float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              mma_m16n8k16(c, a0, x[b][0]);
              mma_m16n8k16(c, a1, x[b][1]);
              tot[b][m][0] += lo * c[0];
              tot[b][m][1] += lo * c[1];
              tot[b][m][2] += up * c[2];
              tot[b][m][3] += up * c[3];
            }
          }
        }
      }
      if ((k0 + KW) % 1024u == 0u) { /* four ranges of 1,024 columns are summed one by one, and then their sums */
        const uint32_t range = k0 / 1024u;
#pragma unroll
        for (uint32_t j = 0; j < NB * 16u; j++) {
          float &a = tot[j >> 4][(j >> 2) & 3u][j & 3u], &b = sum[j >> 4][(j >> 2) & 3u][j & 3u];
          const float t = (range == 0u ? 0.0f : b) + a;
          if (range == 3u) {
            a = t;
          } else {
            b = t;
            a = 0.0f;
          }
        }
      }
    }
    __syncthreads(); /* epilogue reuses smem */

    /* A batch at a time through the warp's part of shared memory: output 8·i + s of its 64 is at 8·s + i. */
#pragma unroll
    for (uint32_t b = 0; b < NB; b++) {
      const uint32_t r0 = (set * NB + b) * 8u;
      if (r0 >= cnt) break;
#pragma unroll
      for (uint32_t j = 0; j < 16u; j++) part[(2u * tq + (j & 1u)) * M::Row + ((j >> 2) + 4u * ((j >> 1) & 1u)) * 8u + q] = tot[b][j >> 2][j & 3u];
      __syncwarp();
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++) {
        const uint32_t r = i * 2u + (lane >> 4), o4 = lane & 15u; /* outputs 4·o4 … of the warp's */
        const float* v = part + r * M::Row + (o4 & 1u) * 32u + (o4 >> 1);
        const uint32_t row = r0 + r < cnt ? rix[r0 + r] : ~0u;
        if (row == ~0u) continue;
        const float wgt = p.g_weight[ent0 + r0 + r];
        *(float4*)(p.y + (uint64_t)row * kLat + tile * kTile + ow * kOut + o4 * 4u) = make_float4(v[0] * wgt * 4.0f, v[8] * wgt * 4.0f, v[16] * wgt * 4.0f, v[24] * wgt * 4.0f);
      }
      __syncwarp();
    }
    item = ctl[0];
  }
}

SpkStatus launch_columns_gemm(SpkRt* rt, const ExpP& p) {
  using M = Pass;
  const uint32_t smem = M::smem(p.maxg);
  SPK_CUDA(rt, cudaFuncSetAttribute(k_w2_columns_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kColSmemLimit));
  /* One block an SM; fewer when the pass has fewer items: at most a chunk a group and one per Routes routes. */
  const uint64_t worst = ((uint64_t)p.maxg + (uint64_t)p.rows * p.top_k / M::Routes) * M::Subs;
  spk_launch(rt, k_w2_columns_gemm, (uint32_t)(worst < (uint64_t)rt->sm_count ? worst : (uint64_t)rt->sm_count), M::W * 32u, smem, p);
  return spk_launched(rt, "expert W2 columns gemm");
}

/* ---- at load ------------------------------------------------------------------------------------- */

struct ToColumnsP {
  const uint8_t* w2;  /* W2 of the first expert, by row … */
  uint64_t stride;    /* … and the bytes to the next one's */
  uint8_t* image;     /* W2 by column, kW2 bytes an expert */
  uint32_t* count;    /* far rows | crowded tiles | rows with an exponent of 0 or 255 */
};

/* The scales. A block is a tile of an expert and a thread one of its rows; without WRITE it only counts. */
template <bool WRITE>
__global__ void __launch_bounds__(kTile) k_columns_scales(ToColumnsP p) {
  __shared__ uint32_t d4[kTile][kGroups / 4u]; /* the deltas, a byte each */
  __shared__ uint8_t is_far[kTile];
  const uint32_t row = threadIdx.x, expert = blockIdx.x / 3u, tile = blockIdx.x % 3u;
  const uint32_t* e4 = (const uint32_t*)(p.w2 + (uint64_t)expert * p.stride + kCodes + (tile * kTile + row) * kGroups);
  uint32_t lo = 255u, hi = 0u;
  for (uint32_t i = 0; i < kGroups / 4u; i++) {
    const uint32_t v = e4[i];
    d4[row][i] = v;
    for (uint32_t b = 0; b < 32u; b += 8u) {
      const uint32_t x = (v >> b) & 255u;
      lo = min(lo, x);
      hi = max(hi, x);
    }
  }
  const bool far = hi - lo > kSpan;
  is_far[row] = far;
  __syncthreads();
  uint32_t place = 0u, all = 0u;
  for (uint32_t r = 0; r < kTile; r++) {
    if (r < row) place += is_far[r];
    all += is_far[r];
  }
  if (!WRITE) {
    if (far) atomicAdd(&p.count[0], 1u);
    if (row == 0u && all > kCrowded) atomicAdd(&p.count[1], 1u);
    if (lo == 0u || hi == 255u) atomicAdd(&p.count[2], 1u);
    return;
  }
  uint8_t* plane = p.image + (uint64_t)expert * kW2 + kCodes + tile * kPart;
  if (all > kCrowded) {
    for (uint32_t i = 0; i < kGroups / 4u; i++) ((uint32_t*)(plane + row * kGroups))[i] = d4[row][i];
    return;
  }
  plane[kBaseAt + row] = (uint8_t)(far ? kFar : lo);
  plane[kFarNoAt + row] = (uint8_t)(far ? place : 0u);
  if (row < kGroups) plane[kMarkAt + row] = (uint8_t)kFar;
  auto list = [&](uint32_t at) { return (uint32_t*)(plane + kFarAt + at * kGroups); };
  if (far)
    for (uint32_t i = 0; i < kGroups / 4u; i++) list(place)[i] = d4[row][i];
  if (row >= all && row < kFarRows) /* the places nobody has: every byte of the plane is written */
    for (uint32_t i = 0; i < kGroups / 4u; i++) list(row)[i] = 0u;
  __syncthreads();
  for (uint32_t i = 0; i < kGroups / 4u; i++) d4[row][i] = far ? 0u : d4[row][i] - lo * 0x01010101u;
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < kGroups * 4u; i += kTile) { /* word i % 4 of a group: 16 rows */
    const uint32_t g = i / 4u, r0 = i % 4u * 16u;
    /* the 64 bytes of a group are 16 words; four threads' turns would make 4 × 4 of them */
    for (uint32_t q = 0; q < 4u; q++) {
      uint32_t v = 0u;
      for (uint32_t r = 0; r < 16u; r++) v |= ((d4[r0 + 64u * q + r][g / 4u] >> (8u * (g & 3u))) & 3u) << (2u * r);
      ((uint32_t*)(plane + g * (kTile / 4u)))[4u * q + i % 4u] = v;
    }
  }
}

/* The codes: a block turns 256 rows of 256 columns, a line of each row into a line of each column. */
__global__ void __launch_bounds__(256) k_columns_codes(ToColumnsP p) {
  __shared__ uint32_t turned[256][32];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t expert = blockIdx.x / 48u, tile = blockIdx.x % 48u / 16u, col0 = blockIdx.x % 16u * 256u;
  const uint32_t* rows = (const uint32_t*)(p.w2 + (uint64_t)expert * p.stride + tile * kTile * (kMid / 2u) + col0 / 2u);
  for (uint32_t k = 0; k < 4u; k++) {
    uint32_t v[8], t[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; /* eight rows of eight columns */
#pragma unroll
    for (uint32_t r = 0; r < 8u; r++) v[r] = rows[(32u * warp + 8u * k + r) * (kMid / 8u) + lane];
#pragma unroll
    for (uint32_t c = 0; c < 8u; c++)
#pragma unroll
      for (uint32_t r = 0; r < 8u; r++) t[c] |= ((v[r] >> (4u * c)) & 15u) << (4u * r);
#pragma unroll
    for (uint32_t c = 0; c < 8u; c++) turned[8u * lane + c][4u * warp + k] = t[c];
  }
  __syncthreads();
  uint8_t* to = p.image + (uint64_t)expert * kW2 + tile * (kTile / 2u) + col0 * kColBytes;
  for (uint32_t i = tid; i < 2048u; i += 256u) ((uint4*)(to + i / 8u * kColBytes))[i % 8u] = *(const uint4*)&turned[i / 8u][4u * (i % 8u)];
}

}  // namespace

SpkStatus spk_columns_w2(SpkRt* rt, const SpkExpertArgs* a, bool lines, bool queue) {
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_MXFP4>(rt, a, "K08 columns", p1, p2));
  SPK_REQUIRE(rt, spk_by_column(a->experts) && ((uintptr_t)p2.x & 15u) == 0, "K08 columns: W2 is not stored by column, or h is not 16-byte aligned");
  if (!queue) p2.next = nullptr;
  if (!lines && queue && a->rows > kPassRows) return launch_columns_gemm(rt, p2);
  /* As the line stages of k06_experts.cu: a window of several rows is not a dependent launch, one row is. */
  if (a->experts.aux == SPK_AUX_W2_CROWDED) return lines ? launch_columns<O_LINE, 4u, true>(rt, p2, a->rows == 1u) : launch_columns<O_TILE, 2u, true>(rt, p2, false);
  return lines ? launch_columns<O_LINE, 4u, false>(rt, p2, a->rows == 1u) : launch_columns<O_TILE, 2u, false>(rt, p2, false);
}

extern "C" SpkStatus spk_rt_w2_columns(SpkRt* rt, const SpkWeight* w, void* image, uint64_t image_bytes, SpkColumnsStats* out) {
  if (!rt || !w || !image || !out) return spk_fail(rt, SPK_E_INVALID, "spk_rt_w2_columns: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "reordering experts during a graph capture");
  SPK_REQUIRE(rt, w->format == SPK_FMT_MXFP4 && w->n == kMid && w->k == kLat && w->aux == 0 && w->dev && w->stride_bytes == kRecord && w->bytes > 0 && w->bytes % kRecord == 0,
              "spk_rt_w2_columns: not MXFP4 experts [%u, %u] by row", kMid, kLat);
  SPK_REQUIRE(rt, (((uintptr_t)w->dev | (uintptr_t)image) & 127u) == 0, "spk_rt_w2_columns: experts and image must be line-aligned");
  SPK_REQUIRE(rt, image_bytes >= kW2, "spk_rt_w2_columns: the image has room for no expert");
  const uint32_t n = (uint32_t)(w->bytes / kRecord), room = (uint32_t)(image_bytes / kW2 < n ? image_bytes / kW2 : n);
  ToColumnsP p;
  p.w2 = (const uint8_t*)w->dev + kW2;
  p.stride = kRecord;
  p.image = (uint8_t*)image;
  p.count = (uint32_t*)rt->probe_out;
  SPK_CUDA(rt, cudaMemsetAsync(p.count, 0, 12, rt->stream));
  spk_launch_alone(rt, k_columns_scales<false>, 3u * n, kTile, 0, p);
  SPK_TRY(spk_launched(rt, "W2 columns, count"));
  SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
  uint32_t count[3];
  SPK_CUDA(rt, cudaMemcpy(count, p.count, sizeof count, cudaMemcpyDeviceToHost));
  *out = {n, count[0], count[1], 0u};
  if (count[2] != 0u) return SPK_OK; /* the caller reads out->aux */
  for (uint32_t e = 0; e < n; e += room) {
    const uint32_t m = n - e < room ? n - e : room;
    p.w2 = (const uint8_t*)w->dev + (uint64_t)e * kRecord + kW2;
    spk_launch_alone(rt, k_columns_codes, 48u * m, 256, 0, p);
    spk_launch_alone(rt, k_columns_scales<true>, 3u * m, kTile, 0, p);
    SPK_TRY(spk_launched(rt, "W2 columns"));
    SPK_CUDA(rt, cudaMemcpy2DAsync((void*)p.w2, kRecord, p.image, kW2, kW2, m, cudaMemcpyDeviceToDevice, rt->stream));
  }
  SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
  out->aux = count[1] != 0u ? SPK_AUX_W2_CROWDED : SPK_AUX_W2_COLUMNS;
  return SPK_OK;
}

/* k10_prefill.cu — K10 gdp_prefill: the gated delta-product mixer over a prefill window
 * (CUDA_KERNELS.md K10; sparkplug-core::reference::k09 is the oracle). K09, the same mixer over the
 * windows of a step, is k09_decode.cu; both take their arithmetic from k09_gdp.cuh, so a state
 * reached by prefill is bit-identical to the one decode reaches (P-11).
 *
 *   k_gdp_gates the decay and the β_j of every (head, token), into the records.
 *   k_gdp_prep_scan / k_gdp_norm
 *               a window of the model's geometry. One block an SM takes half the state rows of a head: four of its warps run
 *               the recurrence, sequential over tokens, and four compute the q̂, k̂_j and v_j of the next tokens from u into
 *               shared memory. Those vectors never go to memory: written by one kernel and read by the next they were 68 KB
 *               a token, twice. The norm, which needs every row of a token, is its own launch.
 *   k_gdp_prep_rows / k_gdp_scan_rows / k_gdp_norm
 *               the same for other geometries, with the vectors in the records: a head is several blocks of dv/parts rows on
 *               as many SMs, and the lines of the records of the next tokens are requested while the current one runs
 *               (M1_NOTES.md §3).
 *   k_gdp_prep / k_gdp_scan
 *               the same work for windows under 16 rows and geometries outside the kernels above.
 *               prep: one block of eight warps per (head, token, role) — role 0 computes the decay
 *               and q̂, role j + 1 computes β_j, k̂_j and v_j; the gate's dot product over d is eight
 *               segments, one per warp, read as whole lines and added in segment order. scan: one
 *               block per head with the state in registers, then the conv windows of the stored
 *               states and the norm.
 *
 * A state row of dk values belongs to dk/8 threads (k_gdp_prep_scan: to four), and thread `part` of them holds the values
 * part, part + dk/8, …: one load instruction of a warp then reads 16 consecutive values of each of
 * its rows, half a line, instead of one value from each of 32 places (M1_NOTES.md §5.2).
 *
 * Record of one (head, token), f32:   e | β[nh] | pad to 4 | k̂[nh][dk] | v[nh][dv] | q̂[dk]
 * (24 × 708 × 4 B = 67,968 B per token for NemoChonk-Nano). Once the scan has consumed v_0 its
 * slot holds the gated read y[dv], the input of the norm phase.
 *
 * Operation order is fixed with __fmaf_rn / __fmul_rn / __fadd_rn. Sums are trees (per lane, then
 * across lanes), so values differ from the reference's sequential sums by rounding only. The conv
 * is exact: products of two BF16 values are exact in FP32.
 */
#include "k09_gdp.cuh"

namespace {

using namespace gdp;
const uint32_t kPrepChunks = 8;  /* 32-channel chunks of q̂ or k̂: key dimension ≤ 256 */

struct GdpP {
  const uint16_t* u;             /* [rows, width]: q ‖ k ‖ v ‖ gate */
  const uint16_t* x;             /* [rows, d] */
  uint16_t* out;                 /* [rows, heads·dv] */
  float* rec;                    /* [heads, rows, rech] */
  const uint16_t* decay_beta;    /* [heads + heads·nh, d] */
  const uint16_t* conv;          /* [channels, 4] */
  const uint16_t* decay_params;  /* a_log[heads] ‖ dt_bias[heads] */
  const uint16_t* o_norm;        /* [heads·dv] */
  const SpkSlotView* slot;
  const uint64_t* bitmap;        /* 128 grid positions, may be null */
  uint8_t* ckpt;                 /* checkpoint buffer, may be null */
  uint64_t ring_offset, start_position, s_bytes;
  float qscale;
  uint32_t ring_in, ring_out;
  uint32_t rows, heads, dk, dv, nh, d;
  uint32_t width, ch, qd, kd, od;      /* row of u; conv channels; q and k channel counts; out row */
  uint32_t koff, voff, qoff, rech;     /* record layout */
  uint32_t tpr, tpr_log2;              /* threads per state row */
  uint32_t gated;                      /* the gates are in the records already (k_gdp_gates) */
  uint32_t windows;                    /* k_gdp_norm stores the conv windows, which the kernel before it left */
};

/* The ring as this launch sees it. Entry indices are reduced modulo ring_entries: a kernel cannot
 * report "ring entry out of range" as the reference does. */
struct GdpRing {
  uint8_t* ring;
  uint64_t stride, lo, hi, first_grid;
  uint32_t entries, base;
};

__device__ __forceinline__ GdpRing gdp_ring(const GdpP& p) {
  GdpRing g;
  g.ring = (uint8_t*)p.slot->ring;
  g.stride = p.slot->recurrent_bytes;
  g.entries = p.slot->ring_entries;
  g.base = p.ring_in % g.entries;
  g.lo = g.hi = 0;
  if (p.bitmap && p.ckpt) {
    g.lo = p.bitmap[0];
    g.hi = p.bitmap[1];
  }
  g.first_grid = (p.start_position / 64u + 1u) * 64u;
  return g;
}

__device__ __forceinline__ uint8_t* gdp_entry(const GdpP& p, const GdpRing& g, uint32_t entry) {
  return g.ring + (uint64_t)(entry % g.entries) * g.stride + p.ring_offset;
}

/* Where the state after row r goes besides ring_out, or null: the k-th record of the checkpoint
 * buffer when the position is a requested grid position. */
__device__ __forceinline__ uint8_t* gdp_dst(const GdpP& p, const GdpRing& g, uint32_t r) {
  const uint64_t pos = p.start_position + r + 1u;
  if ((pos & 63u) != 0 || pos < g.first_grid) return nullptr;
  const uint64_t bit = (pos - g.first_grid) >> 6;
  if (bit >= 128u) return nullptr;
  const uint64_t word = bit < 64u ? g.lo : g.hi;
  if (((word >> (bit & 63u)) & 1ull) == 0) return nullptr;
  const uint32_t k = bit < 64u ? (uint32_t)__popcll(g.lo & ((1ull << bit) - 1ull))
                               : (uint32_t)(__popcll(g.lo) + __popcll(g.hi & ((1ull << (bit - 64u)) - 1ull)));
  return p.ckpt + (uint64_t)k * g.stride + p.ring_offset;
}

/* Raw input `idx` of channel i in the sequence (window of the source state, then the rows of u). */
__device__ __forceinline__ float gdp_tap(const GdpP& p, const uint16_t* win, uint32_t i, uint32_t idx) {
  return bf16_to_f32(idx < 3u ? win[(uint64_t)i * 3u + idx] : p.u[(uint64_t)(idx - 3u) * p.width + i]);
}

/* Causal conv (kernel 4) of channel i at row r, then SiLU. The four weights are one 8-byte load. */
__device__ __forceinline__ float conv_silu(const GdpP& p, const uint16_t* win, uint32_t i, uint32_t r) {
  const uint64_t cw = *(const uint64_t*)(p.conv + (uint64_t)i * 4u);
  return siluf(conv4(gdp_tap(p, win, i, r), gdp_tap(p, win, i, r + 1u), gdp_tap(p, win, i, r + 2u), bf16_to_f32(p.u[(uint64_t)r * p.width + i]), cw));
}

const uint32_t kGateRows = 8, kGateOuts = 8; /* k_gdp_gates: tokens × gate rows per block */

/* The gates of a window (decay and β_j of every head, from decay_beta · x) for kGateRows tokens ×
 * kGateOuts gate rows per block, into the records; k_gdp_prep then skips them. The arithmetic is
 * k_gdp_prep's to the last rounding — warp s sums segment s of the dot product lane by lane, the
 * segments are added in order, then the warp's tree — so a window's gates equal decode's bit for
 * bit. What changes is the traffic: prep reads a token's x row once per gate (96 times), here an
 * x row and a gate row each serve eight dot products. */
__global__ void __launch_bounds__(kPrepWarps * 32) k_gdp_gates(GdpP p) {
  spk_pdl_entry();
  __shared__ float seg[kPrepWarps][16][32];
  const uint32_t lane = threadIdx.x & 31u, s = threadIdx.x >> 5;
  /* Gate groups are the fast grid index: the blocks that read the same x rows run together, so x
   * comes from DRAM once (with tokens fastest it is larger than L2 and came once per group). */
  const uint32_t r0 = blockIdx.y * kGateRows, o0 = blockIdx.x * kGateOuts, nout = p.heads * (p.nh + 1u);
  const uint32_t hw = p.d / 2u, iters = (hw + 31u) / 32u, per = (iters + kPrepWarps - 1u) / kPrepWarps;
  const uint32_t* xw = (const uint32_t*)p.x;
  const uint32_t* ww = (const uint32_t*)p.decay_beta;
  float acc[kGateRows][kGateOuts];
#pragma unroll
  for (uint32_t t = 0; t < kGateRows; t++)
#pragma unroll
    for (uint32_t o = 0; o < kGateOuts; o++) acc[t][o] = 0.0f;
  for (uint32_t it = s * per; it < min((s + 1u) * per, iters); it++) {
    const uint32_t i = it * 32u + lane;
    if (i >= hw) continue;
    uint32_t xv[kGateRows], wv[kGateOuts];
#pragma unroll
    for (uint32_t t = 0; t < kGateRows; t++) xv[t] = r0 + t < p.rows ? xw[(uint64_t)(r0 + t) * hw + i] : 0u;
#pragma unroll
    for (uint32_t o = 0; o < kGateOuts; o++) wv[o] = o0 + o < nout ? ww[(uint64_t)(o0 + o) * hw + i] : 0u;
#pragma unroll
    for (uint32_t t = 0; t < kGateRows; t++) {
#pragma unroll
      for (uint32_t o = 0; o < kGateOuts; o++) {
        acc[t][o] = __fmaf_rn(__uint_as_float(wv[o] << 16), __uint_as_float(xv[t] << 16), acc[t][o]);
        acc[t][o] = __fmaf_rn(__uint_as_float(wv[o] & 0xFFFF0000u), __uint_as_float(xv[t] & 0xFFFF0000u), acc[t][o]);
      }
    }
  }
  /* The (token, gate) pairs in rounds of 16; warp s closes pairs 2s and 2s + 1 of a round. */
  static_assert(kGateRows * kGateOuts % 16u == 0, "whole rounds of 16 pairs");
#pragma unroll
  for (uint32_t k = 0; k < kGateRows * kGateOuts / 16u; k++) {
#pragma unroll
    for (uint32_t t = 0; t < kGateRows; t++)
#pragma unroll
      for (uint32_t o = 0; o < kGateOuts; o++)
        if ((t * kGateOuts + o) / 16u == k) seg[s][(t * kGateOuts + o) % 16u][lane] = acc[t][o];
    __syncthreads();
    for (uint32_t j = 0; j < 2u; j++) {
      const uint32_t pp = 2u * s + j, q = 16u * k + pp, r = r0 + q / kGateOuts, ri = o0 + q % kGateOuts;
      float tot = seg[0][pp][lane];
      for (uint32_t m = 1; m < kPrepWarps; m++) tot = __fadd_rn(tot, seg[m][pp][lane]);
      tot = warp_sum(tot);
      if (lane == 0 && r < p.rows && ri < nout) {
        const uint32_t hh = ri < p.heads ? ri : (ri - p.heads) / p.nh, w = ri < p.heads ? 0u : 1u + (ri - p.heads) % p.nh;
        float gate;
        if (w == 0) {
          gate = decay_gate(tot, bf16_to_f32(p.decay_params[hh]), bf16_to_f32(p.decay_params[p.heads + hh]));
        } else {
          gate = sigmoidf(tot);
        }
        p.rec[((uint64_t)hh * p.rows + r) * p.rech + w] = gate;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kPrepWarps * 32) k_gdp_prep(GdpP p) {
  /* The gate row of the block's first item into L2 before the wait for u and x (common.cuh). */
  {
    const uint32_t w = blockIdx.y % (p.nh + 1u);
    const uint16_t* wr = p.decay_beta + (uint64_t)(w == 0 ? blockIdx.x : p.heads + blockIdx.x * p.nh + (w - 1u)) * p.d;
    if (blockIdx.y < p.rows * (p.nh + 1u)) spk_prefetch_l2(wr, (uint64_t)p.d * 2u, threadIdx.x, blockDim.x);
  }
  spk_pdl_entry();
  __shared__ float seg[kPrepWarps][32];  /* per lane: the segments of the gate's dot product */
  __shared__ float cv[kPrepChunks][32];  /* the role's vector before its normalisation */
  __shared__ float rinv_s;
  const uint32_t lane = threadIdx.x & 31u, s = threadIdx.x >> 5, hh = blockIdx.x;
  const uint32_t roles = p.nh + 1u, items = p.rows * roles;
  const GdpRing g = gdp_ring(p);
  const uint16_t* win = (const uint16_t*)(gdp_entry(p, g, g.base) + p.s_bytes);
  /* A lane's words of a row of d columns are lane, lane + 32, …; a segment is `per` of them. */
  const uint32_t hw = p.d / 2u, iters = (hw + 31u) / 32u, per = (iters + kPrepWarps - 1u) / kPrepWarps;
  const uint32_t vchunks = (p.dk + 31u) / 32u, wchunks = (p.dv + 31u) / 32u;
  for (uint32_t item = blockIdx.y; item < items; item += gridDim.y) {
    const uint32_t r = item / roles, w = item - r * roles;
    float* rec = p.rec + ((uint64_t)hh * p.rows + r) * p.rech;
    /* The gate of this role: decay (role 0) or β_j, from decay_beta · x in FP32. This warp's
     * segment, both columns of a word in order. */
    const uint32_t* xr = (const uint32_t*)(p.x + (uint64_t)r * p.d);
    const uint32_t* wr = (const uint32_t*)(p.decay_beta + (uint64_t)(w == 0 ? hh : p.heads + hh * p.nh + (w - 1u)) * p.d);
    float acc = 0.0f;
    for (uint32_t it = s * per; it < (p.gated ? 0u : min((s + 1u) * per, iters)); it++) {
      const uint32_t i = it * 32u + lane;
      if (i < hw) {
        const uint32_t a = wr[i], b = xr[i];
        acc = __fmaf_rn(__uint_as_float(a << 16), __uint_as_float(b << 16), acc);
        acc = __fmaf_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), acc);
      }
    }
    seg[s][lane] = acc;
    /* The vectors of this role, a chunk per warp: q̂ (role 0) or k̂_j, then v_j. */
    const uint32_t base = w == 0 ? hh * p.dk : p.qd + (hh * p.nh + (w - 1u)) * p.dk;
    for (uint32_t ch = s; ch < vchunks + (w != 0 ? wchunks : 0u); ch += kPrepWarps) {
      if (ch < vchunks) {
        const uint32_t e = ch * 32u + lane;
        cv[ch][lane] = e < p.dk ? conv_silu(p, win, base + e, r) : 0.0f;
      } else {
        const uint32_t e = (ch - vchunks) * 32u + lane;
        if (e < p.dv) rec[p.voff + (w - 1u) * p.dv + e] = conv_silu(p, win, p.qd + p.kd + (hh * p.nh + (w - 1u)) * p.dv + e, r);
      }
    }
    __syncthreads();
    if (s == 0) {
      float tot = seg[0][lane];
      for (uint32_t k = 1; k < kPrepWarps; k++) tot = __fadd_rn(tot, seg[k][lane]);
      tot = warp_sum(tot);
      float gate;
      if (w == 0) {
        gate = decay_gate(tot, bf16_to_f32(p.decay_params[hh]), bf16_to_f32(p.decay_params[p.heads + hh]));
      } else {
        gate = sigmoidf(tot);
      }
      if (lane == 0 && !p.gated) rec[w] = gate;
      /* The L2 norm of the vector; the epsilon is inside the square root. */
      float ss = 0.0f;
      for (uint32_t ch = 0; ch < vchunks; ch++) ss = __fmaf_rn(cv[ch][lane], cv[ch][lane], ss);
      ss = warp_sum(ss);
      if (lane == 0) rinv_s = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));
    }
    __syncthreads();
    const float rinv = rinv_s;
    float* dst = rec + (w == 0 ? p.qoff : p.koff + (w - 1u) * p.dk);
    for (uint32_t ch = s; ch < vchunks; ch += kPrepWarps) {
      const uint32_t e = ch * 32u + lane;
      if (e < p.dk) {
        float v = __fmul_rn(cv[ch][lane], rinv);
        if (w == 0) v = __fmul_rn(v, p.qscale);
        dst[e] = v;
      }
    }
    __syncthreads();
  }
}

/* k_gdp_prep for a window whose gates k_gdp_gates wrote: what is left of an item needs no block,
 * so a warp takes a whole (head, token, role) item and eight warps of a block eight items, with
 * no barrier. The operations and their order are k_gdp_prep's (a lane holds elements lane,
 * lane + 32, … of a vector, which is prep's chunk order), so the record is the same bit for bit. */
__global__ void __launch_bounds__(kPrepWarps * 32) k_gdp_prep_rows(GdpP p) {
  spk_pdl_entry();
  const uint32_t lane = threadIdx.x & 31u, roles = p.nh + 1u;
  const uint64_t item = (uint64_t)blockIdx.x * kPrepWarps + (threadIdx.x >> 5);
  if (item >= (uint64_t)p.rows * p.heads * roles) return;
  /* Items in (token, head, role) order: the warps of a block share u's rows. */
  const uint32_t w = (uint32_t)(item % roles), hh = (uint32_t)((item / roles) % p.heads), r = (uint32_t)(item / ((uint64_t)roles * p.heads));
  const GdpRing g = gdp_ring(p);
  const uint16_t* win = (const uint16_t*)(gdp_entry(p, g, g.base) + p.s_bytes);
  float* rec = p.rec + ((uint64_t)hh * p.rows + r) * p.rech;
  const uint32_t vchunks = (p.dk + 31u) / 32u;
  const uint32_t base = w == 0 ? hh * p.dk : p.qd + (hh * p.nh + (w - 1u)) * p.dk;
  float cv[kPrepChunks];
  float ss = 0.0f;
#pragma unroll
  for (uint32_t ch = 0; ch < kPrepChunks; ch++) {
    const uint32_t e = ch * 32u + lane;
    cv[ch] = ch < vchunks && e < p.dk ? conv_silu(p, win, base + e, r) : 0.0f;
    if (ch < vchunks) ss = __fmaf_rn(cv[ch], cv[ch], ss);
  }
  if (w != 0) {
    for (uint32_t e = lane; e < p.dv; e += 32u) rec[p.voff + (w - 1u) * p.dv + e] = conv_silu(p, win, p.qd + p.kd + (hh * p.nh + (w - 1u)) * p.dv + e, r);
  }
  ss = warp_sum(ss);
  const float rinv = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));
  float* dst = rec + (w == 0 ? p.qoff : p.koff + (w - 1u) * p.dk);
#pragma unroll
  for (uint32_t ch = 0; ch < kPrepChunks; ch++) {
    const uint32_t e = ch * 32u + lane;
    if (ch < vchunks && e < p.dk) {
      float v = __fmul_rn(cv[ch], rinv);
      if (w == 0) v = __fmul_rn(v, p.qscale);
      dst[e] = v;
    }
  }
}

/* The conv window after row r of channel i: the three most recent raw inputs, oldest first.
 * s1 and s2 are the source window's newer two, read before any store (a destination may be the
 * source entry). */
__device__ __forceinline__ void gdp_put_window(const GdpP& p, uint8_t* dst, uint32_t i, uint32_t r, uint16_t s1, uint16_t s2) {
  uint16_t* w = (uint16_t*)(dst + p.s_bytes) + (uint64_t)i * 3u;
#pragma unroll
  for (uint32_t k = 0; k < 3u; k++) {
    const uint32_t idx = r + 1u + k;
    w[k] = idx == 1u ? s1 : idx == 2u ? s2 : p.u[(uint64_t)(idx - 3u) * p.width + i];
  }
}

/* The conv windows of every stored state, for the channels c, c + step, … of head hh. */
__device__ __forceinline__ void gdp_store_windows(const GdpP& p, uint32_t hh, uint32_t c, uint32_t step) {
  const GdpRing g = gdp_ring(p);
  const uint16_t* swin = (const uint16_t*)(gdp_entry(p, g, g.base) + p.s_bytes);
  uint8_t* const last = gdp_entry(p, g, p.ring_out);
  const uint32_t kc = p.nh * p.dk, hch = p.dk + kc + p.nh * p.dv;
  const uint32_t first = (uint32_t)((64u - ((p.start_position + 1u) & 63u)) & 63u);
  for (; c < hch; c += step) {
    const uint32_t i = c < p.dk ? hh * p.dk + c : c < p.dk + kc ? p.qd + hh * kc + (c - p.dk) : p.qd + p.kd + hh * p.nh * p.dv + (c - p.dk - kc);
    const uint16_t s1 = swin[(uint64_t)i * 3u + 1u], s2 = swin[(uint64_t)i * 3u + 2u];
    for (uint32_t r = first; r < p.rows; r += 64u) {
      uint8_t* dst = gdp_dst(p, g, r);
      if (dst != nullptr) gdp_put_window(p, dst, i, r, s1, s2);
    }
    gdp_put_window(p, last, i, p.rows - 1u, s1, s2);
  }
}

/* Gated per-head RMSNorm (eps 1e-5) of token t, by one warp: y is the scan's gated read. */
__device__ __forceinline__ void gdp_norm_row(const GdpP& p, uint32_t hh, uint32_t t, uint32_t lane) {
  const float* y = p.rec + ((uint64_t)hh * p.rows + t) * p.rech + p.voff;
  const uint16_t* on = p.o_norm + hh * p.dv;
  float ss = 0.0f;
  for (uint32_t a = lane; a < p.dv; a += 32u) ss = __fmaf_rn(y[a], y[a], ss);
  ss = warp_sum(ss);
  const float rinv = 1.0f / sqrtf(__fadd_rn(ss / (float)p.dv, 1e-5f));
  uint16_t* o = p.out + (uint64_t)t * p.od + hh * p.dv;
  for (uint32_t a = lane; a < p.dv; a += 32u) o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rinv), bf16_to_f32(on[a])));
}

__global__ void __launch_bounds__(kScanThreads) k_gdp_scan(GdpP p) {
  spk_pdl_entry();
  const uint32_t tid = threadIdx.x, hh = blockIdx.x, lane = tid & 31u;
  const uint32_t row = tid >> p.tpr_log2, part = tid & (p.tpr - 1u);
  /* Threads past the last row (block sizes are whole warps) run on row 0 and store nothing: every
   * lane takes part in the shuffles. */
  const bool live = row < p.dv;
  const uint32_t arow = live ? row : 0u, tpr = p.tpr; /* the thread's elements: part + i · tpr */
  const GdpRing g = gdp_ring(p);
  const uint8_t* src = gdp_entry(p, g, g.base);
  uint8_t* const last = gdp_entry(p, g, p.ring_out);
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + part) * 4u;
  float S[kEpt];
  load8(S, (const float*)(src + soff), tpr);
  float* rec = p.rec + (uint64_t)hh * p.rows * p.rech;
  const uint16_t* gate = p.u + p.ch + hh * p.dv + arow;
  for (uint32_t r = 0; r < p.rows; r++, rec += p.rech, gate += p.width) {
    /* Decay once per token, before the updates. */
    const float e = rec[0];
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
    for (uint32_t j = 0; j < p.nh; j++) {
      float k[kEpt];
      load8(k, rec + p.koff + j * p.dk + part, tpr);
      const float sk = group_sum(dot_part(S, k), tpr);
      const float vp = __fmul_rn(__fsub_rn(rec[p.voff + j * p.dv + arow], sk), rec[1u + j]);
#pragma unroll
      for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, k[i], S[i]);
    }
    /* The read uses the state after all updates; the output gate comes before the norm. */
    float q[kEpt];
    load8(q, rec + p.qoff + part, tpr);
    const float o = group_sum(dot_part(S, q), tpr);
    if (live && part == 0) rec[p.voff + arow] = __fmul_rn(o, siluf(bf16_to_f32(*gate)));
    uint8_t* dst = gdp_dst(p, g, r);
    if (dst != nullptr && live) store8((float*)(dst + soff), tpr, S);
  }
  if (live) store8((float*)(last + soff), tpr, S);
  __syncthreads();

  gdp_store_windows(p, hh, tid, blockDim.x);

  /* Gated per-head RMSNorm (eps 1e-5), one warp per token. */
  for (uint32_t t = tid >> 5; t < p.rows; t += blockDim.x >> 5) gdp_norm_row(p, hh, t, lane);
}

const uint32_t kScanMaxNh = 4;   /* updates per token whose vectors the row scan holds in registers */
const uint32_t kScanStages = 8;  /* tokens of records in flight to shared memory */

/* Shared bytes of k_gdp_scan_rows: records[stages][rech rounded to 32] f32 | gates[stages][rows]
 * bf16 | y[2][rows] f32. */
uint32_t scan_rows_smem(uint32_t rech, uint32_t hrows) { return kScanStages * (4u * ((rech + 31u) & ~31u) + 2u * hrows) + 8u * hrows; }

/* The recurrence of k_gdp_scan for rows [part · dv/parts, (part + 1) · dv/parts) of head blockIdx.x,
 * part = blockIdx.y, then the state stores and the conv windows of the stored states (channels
 * shared between the blocks of a head). Every operation on a state row and its order are those of
 * k_gdp_scan: only where the operands come from differs.
 *
 * A token's record is the same for every thread of the block. The block copies the records and
 * output gates of the next kScanStages − 1 tokens into a ring in shared memory with cp.async, so a
 * token's arithmetic never waits for memory: with one token ahead, held in registers, every token
 * took the latency of a DRAM round trip (1.4 µs) whatever the arithmetic. The gated reads leave as
 * one line per token. Needs rech a multiple of 4 floats and an even number of rows per block. */
__global__ void __launch_bounds__(kScanThreads / 2u) k_gdp_scan_rows(GdpP p) {
  spk_pdl_entry();
  extern __shared__ float sm[];
  const uint32_t tpr = p.tpr, tpr_log2 = p.tpr_log2;
  const uint32_t tid = threadIdx.x, hh = blockIdx.x, half = blockIdx.y, warp = tid >> 5, lane = tid & 31u;
  const uint32_t hrows = p.dv / gridDim.y, lrow = tid >> tpr_log2, part = tid & (tpr - 1u);
  const bool live = lrow < hrows;
  const uint32_t brow = live ? lrow : 0u, arow = half * hrows + brow;
  const uint32_t rw = (p.rech + 31u) & ~31u;
  uint16_t* const gates = (uint16_t*)(sm + kScanStages * rw);
  float* const ys = (float*)(gates + kScanStages * hrows);
  const GdpRing g = gdp_ring(p);
  const uint8_t* src = gdp_entry(p, g, g.base);
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + part) * 4u;
  float S[kEpt];
  load8(S, (const float*)(src + soff), tpr);
  float* const rec0 = p.rec + (uint64_t)hh * p.rows * p.rech;
  const uint16_t* const gate0 = p.u + p.ch + hh * p.dv + half * hrows;
  const uint32_t nh = p.nh, rech16 = p.rech / 4u;
  /* Token t's record and gates into stage t % kScanStages; one commit group per token, empty past
   * the last. */
  auto issue = [&](uint32_t t) {
    if (t < p.rows) {
      float* dst = sm + (t % kScanStages) * rw;
      const float* from = rec0 + (uint64_t)t * p.rech;
      for (uint32_t c = tid; c < rech16; c += blockDim.x) cp_async16(dst + 4u * c, from + 4u * c);
      if (tid < hrows / 2u) cp_async4(gates + (t % kScanStages) * hrows + 2u * tid, gate0 + (uint64_t)t * p.width + 2u * tid);
    }
    cp_commit();
  };
#pragma unroll 1
  for (uint32_t t = 0; t + 1u < kScanStages; t++) issue(t);
  for (uint32_t r = 0; r < p.rows; r++) {
    cp_wait<kScanStages - 2>();
    __syncthreads(); /* token r is in; every thread is done with token r − 1 and its stage */
    issue(r + kScanStages - 1u);
    const float* cur = sm + (r % kScanStages) * rw;
    float* const rec = rec0 + (uint64_t)r * p.rech;
    /* The gated reads of the previous token, one line. */
    if (r > 0 && warp == 0) {
      for (uint32_t a = lane; a < hrows; a += 32u) (rec - p.rech)[p.voff + half * hrows + a] = ys[((r - 1u) & 1u) * hrows + a];
    }

    const float e = cur[0];
    const float gt = bf16_to_f32(gates[(r % kScanStages) * hrows + brow]);
    float k[kScanMaxNh][kEpt], q[kEpt], beta[kScanMaxNh], v[kScanMaxNh];
#pragma unroll
    for (uint32_t j = 0; j < kScanMaxNh; j++) {
      if (j < nh) {
        load8(k[j], cur + p.koff + j * p.dk + part, tpr);
        beta[j] = cur[1u + j];
        v[j] = cur[p.voff + j * p.dv + arow];
      }
    }
    load8(q, cur + p.qoff + part, tpr);
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
#pragma unroll
    for (uint32_t j = 0; j < kScanMaxNh; j++) {
      if (j < nh) {
        const float sk = group_sum(dot_part(S, k[j]), tpr);
        const float vp = __fmul_rn(__fsub_rn(v[j], sk), beta[j]);
#pragma unroll
        for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, k[j][i], S[i]);
      }
    }
    const float o = group_sum(dot_part(S, q), tpr);
    if (live && part == 0) ys[(r & 1u) * hrows + lrow] = __fmul_rn(o, siluf(gt));
    if (((p.start_position + r + 1u) & 63u) == 0) {
      uint8_t* dst = gdp_dst(p, g, r);
      if (dst != nullptr && live) store8((float*)(dst + soff), tpr, S);
    }
  }
  cp_wait<0>();
  __syncthreads();
  if (warp == 0) {
    for (uint32_t a = lane; a < hrows; a += 32u) (rec0 + (uint64_t)(p.rows - 1u) * p.rech)[p.voff + half * hrows + a] = ys[((p.rows - 1u) & 1u) * hrows + a];
  }
  uint8_t* const last = gdp_entry(p, g, p.ring_out);
  if (live) store8((float*)(last + soff), tpr, S);
  __syncthreads();

  gdp_store_windows(p, hh, half * blockDim.x + tid, gridDim.y * blockDim.x); /* the head's channels, split between its blocks */
}

/* The norm phase of k_gdp_scan as its own grid: block (head, group of 8 tokens), a warp per token. */
__global__ void __launch_bounds__(256) k_gdp_norm(GdpP p) {
  spk_pdl_entry();
  if (p.windows) gdp_store_windows(p, blockIdx.x, blockIdx.y * blockDim.x + threadIdx.x, gridDim.y * blockDim.x);
  const uint32_t t = blockIdx.y * 8u + (threadIdx.x >> 5);
  if (t < p.rows) gdp_norm_row(p, blockIdx.x, t, threadIdx.x & 31u);
}

/* The geometry k_gdp_prep_scan is written for, and its shape. */
const uint32_t kRunKey = 128, kRunNh = 3;    /* key dimension, updates per token */
const uint32_t kRunVecs = kRunNh + 1;        /* vectors of a token: k̂_1 … k̂_nh, q̂ */
const uint32_t kRunRows = 32;                /* state rows of a block */
const uint32_t kRunElems = 32;               /* values of a row that a thread holds: part, part + 4, … */
const uint32_t kRunChunk = 16;               /* tokens of a chunk; the checkpoint grid of 64 is a multiple */
const uint32_t kRunGroup = 4;                /* tokens a producer warp computes at once */
const uint32_t kRunUnroll = 4;               /* tokens of the recurrence in one loop body */
/* Floats of a token in shared memory: the vectors [kRunVecs][kRunKey] | v_1 … v_nh and the output gates after their SiLU
 * [kRunVecs][kRunRows] | e, β_1 … β_3. Value b = 16 i + 4 c + part of a vector (part, c < 4) lies at 16 i + 4 part + c: a
 * 128-bit load gives a thread four of its values, and the eight lanes that read the same four are neighbours. Such a load
 * takes an SM's shared memory two clocks; with the lanes of a part four apart it takes four, and with the parts 128 bytes
 * apart, all in one bank, sixteen. */
const uint32_t kRunVals = kRunVecs * kRunKey, kRunHead = kRunVals + kRunVecs * kRunRows, kRunTok = kRunHead + 4u;
const uint32_t kRunSmem = 2u * kRunChunk * kRunTok * 4u; /* bytes, allotted at launch: a block gets more than 48 KiB only that way */
static_assert(64u % kRunChunk == 0 && kRunChunk % kRunGroup == 0, "a grid position ends a chunk, and a chunk is whole groups");

/* A thread's share of a row's dot product, elements part + 4 m of both vectors: the chains of dot_part for the four of the
 * sixteen parts of k_gdp_scan that this thread stands for, then the first two levels of group_sum(…, 16). The caller adds the
 * other two, between lanes, and the sum is that of k_gdp_scan bit for bit. */
__device__ __forceinline__ float run_part(const float s[kRunElems], const float4 k[kRunElems / 4u]) {
  const float* const kv = (const float*)k;
  float part[4];
#pragma unroll
  for (uint32_t c = 0; c < 4u; c++) {
    float a[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) a[i] = __fmul_rn(s[4u * i + c], kv[4u * i + c]);
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) a[i] = __fmaf_rn(s[4u * (i + 4u) + c], kv[4u * (i + 4u) + c], a[i]);
    part[c] = __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3]));
  }
  return __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
}

/* What k_gdp_prep_rows and k_gdp_scan_rows compute, in one kernel: block (head, 32 state rows), alone on its SM. Every
 * operation on a value and its order are theirs; what differs is who computes what, and that the vectors stay in shared memory,
 * in two chunks of kRunChunk tokens that producers and consumers exchange at a barrier.
 *
 * Warps 4 … 7 produce, one role each (q̂ and the output gates; k̂_j and v_j), from u and the gates in the records.
 * Warps 0 … 3 run the recurrence, eight rows each, four lanes a row. The recurrence is one chain of dependent operations a
 * token, so what counts is the latency along it: two shuffles a dot product instead of four, the loads of a token in the time
 * the shuffles before it take, and a token's read-out beside the first update of the next.
 *
 * The conv windows of the stored states are k_gdp_norm's to write (GdpP::windows): a pass may store into the ring entry it
 * starts from, and the other blocks of the head may not have read their window yet. */
__global__ void __launch_bounds__(256) k_gdp_prep_scan(GdpP p) {
  spk_pdl_entry();
  extern __shared__ __align__(16) float sm[];
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, hh = blockIdx.x, row0 = blockIdx.y * kRunRows;
  const GdpRing g = gdp_ring(p);
  const uint8_t* const src = gdp_entry(p, g, g.base);
  float* const rec0 = p.rec + (uint64_t)hh * p.rows * p.rech;
  /* A chunk ends where the position is a multiple of kRunChunk: the first may be shorter. Chunk c is rows [first(c), end(c)). */
  const uint32_t n0 = kRunChunk - (uint32_t)(p.start_position % kRunChunk);
  const uint32_t chunks = p.rows <= n0 ? 1u : 1u + (p.rows - n0 + kRunChunk - 1u) / kRunChunk;
  auto first = [&](uint32_t c) { return c == 0 ? 0u : n0 + (c - 1u) * kRunChunk; };
  auto end = [&](uint32_t c) { return min(p.rows, n0 + c * kRunChunk); };
  if (warp >= 4u) {
    /* Producers. Four elements a lane of the role's vector, and one of its values by state row: v_j, or the output gate. */
    const uint32_t w = warp - 4u, vec = w == 0 ? kRunNh : w - 1u, taps = 5u;
    const uint32_t base = w == 0 ? hh * p.dk : p.qd + (hh * p.nh + (w - 1u)) * p.dk;
    const uint32_t byrow = (w == 0 ? p.ch + hh * p.dv : p.qd + p.kd + (hh * p.nh + (w - 1u)) * p.dv) + row0;
    const uint32_t at = vec * kRunKey + (lane & 16u) + 4u * (lane & 3u) + ((lane >> 2) & 3u); /* of element lane */
    const uint16_t* const win = (const uint16_t*)(src + p.s_bytes);
    uint32_t col[5];
    float cw[5][4];
#pragma unroll
    for (uint32_t i = 0; i < taps; i++) {
      col[i] = i < 4u ? base + 32u * i + lane : byrow + lane;
#pragma unroll
      for (uint32_t k = 0; k < 4u; k++) cw[i][k] = i < 4u || w != 0 ? bf16_to_f32(p.conv[(uint64_t)col[i] * 4u + k]) : 0.0f; /* a gate has no conv */
    }
    /* The lines of u that a chunk reads, and its gates, into L2: 4 a token. */
    auto ahead = [&](uint32_t c) {
      for (uint32_t l = lane; l < 4u * kRunChunk; l += 32u) {
        const uint32_t r = first(c) + (l >> 2), k = l & 3u;
        if (r >= p.rows || (k == 3u && w != 0)) continue;
        const uint16_t* const ur = p.u + (uint64_t)r * p.width;
        const void* const line = k < 2u ? (const void*)(ur + base + 64u * k) : k == 2u ? (const void*)(ur + byrow) : (const void*)(rec0 + (uint64_t)r * p.rech);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
      }
    };
    ahead(0);
    ahead(1);
#pragma unroll 1
    for (uint32_t c = 0; c < chunks; c++) {
      float* const buf = sm + (c & 1u) * kRunChunk * kRunTok;
      const uint32_t lo = first(c), n = end(c) - lo;
      ahead(c + 2u);
      float4 head = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (w == 0 && lane < n) head = *(const float4*)(rec0 + (uint64_t)(lo + lane) * p.rech);
      float x[5][3u + kRunGroup]; /* raw inputs of the conv: three from before the group, then the group's */
#pragma unroll
      for (uint32_t i = 0; i < taps; i++)
#pragma unroll
        for (uint32_t k = 0; k < 3u; k++) x[i][k] = i < 4u || w != 0 ? gdp_tap(p, win, col[i], lo + k) : 0.0f;
#pragma unroll 1
      for (uint32_t t0 = 0; t0 < n; t0 += kRunGroup) {
        float in[5][kRunGroup], y[5][kRunGroup], ss[kRunGroup], rinv[kRunGroup];
#pragma unroll
        for (uint32_t t = 0; t < kRunGroup; t++) {
          const uint16_t* const ur = p.u + (uint64_t)min(lo + t0 + t, p.rows - 1u) * p.width; /* past the end: a row that is there */
#pragma unroll
          for (uint32_t i = 0; i < taps; i++) x[i][3u + t] = bf16_to_f32(ur[col[i]]);
        }
        bool odd = false; /* a value outside silu_in_range */
#pragma unroll
        for (uint32_t t = 0; t < kRunGroup; t++)
#pragma unroll
          for (uint32_t i = 0; i < taps; i++) {
            float a = __fmul_rn(x[i][t], cw[i][0]);
#pragma unroll
            for (uint32_t k = 1; k < 4u; k++) a = __fmaf_rn(x[i][t + k], cw[i][k], a);
            in[i][t] = i == 4u && w == 0 ? x[i][t + 3u] : a;
            odd |= !(fabsf(in[i][t]) < 64.0f);
            y[i][t] = silu_in_range(in[i][t]);
          }
        if (odd) {
          for (uint32_t t = 0; t < kRunGroup; t++)
            for (uint32_t i = 0; i < taps; i++) y[i][t] = siluf(in[i][t]);
        }
        /* The L2 norm of the vector; the epsilon is inside the square root. */
#pragma unroll
        for (uint32_t t = 0; t < kRunGroup; t++) {
          ss[t] = 0.0f;
#pragma unroll
          for (uint32_t i = 0; i < 4u; i++) ss[t] = __fmaf_rn(y[i][t], y[i][t], ss[t]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
          for (uint32_t t = 0; t < kRunGroup; t++) ss[t] = __fadd_rn(ss[t], __shfl_xor_sync(0xFFFFFFFFu, ss[t], o));
        odd = false;
#pragma unroll
        for (uint32_t t = 0; t < kRunGroup; t++) {
          ss[t] = __fadd_rn(ss[t], 1e-6f);
          odd |= !(ss[t] <= 0x1p100f);
          rinv[t] = rcp_in_range(sqrt_in_range(ss[t]));
        }
        if (odd) {
          for (uint32_t t = 0; t < kRunGroup; t++) rinv[t] = 1.0f / sqrtf(ss[t]);
        }
#pragma unroll
        for (uint32_t t = 0; t < kRunGroup; t++) {
          float* const tok = buf + (t0 + t) * kRunTok;
#pragma unroll
          for (uint32_t i = 0; i < 4u; i++) {
            float v = __fmul_rn(y[i][t], rinv[t]);
            if (w == 0) v = __fmul_rn(v, p.qscale);
            tok[at + 32u * i] = v;
          }
          tok[kRunVals + vec * kRunRows + lane] = y[4][t];
        }
#pragma unroll
        for (uint32_t i = 0; i < taps; i++)
#pragma unroll
          for (uint32_t k = 0; k < 3u; k++) x[i][k] = x[i][kRunGroup + k];
      }
      if (w == 0 && lane < n) *(float4*)(buf + lane * kRunTok + kRunHead) = head;
      __syncthreads(); /* chunk c is in, chunk c − 1 is used up */
    }
    __syncthreads();
    return;
  }
  /* The recurrence. */
  const uint32_t part = lane >> 3, row = warp * 8u + (lane & 7u);
  const uint64_t soff = ((uint64_t)(hh * p.dv + row0 + row) * p.dk + part) * 4u;
  auto store = [&](uint8_t* entry, const float s[kRunElems]) {
#pragma unroll
    for (uint32_t m = 0; m < kRunElems; m++) ((float*)(entry + soff))[4u * m] = s[m];
  };
  float S[kRunElems];
#pragma unroll
  for (uint32_t m = 0; m < kRunElems; m++) S[m] = ((const float*)(src + soff))[4u * m];
  float* read = rec0 + p.voff + row0 + row; /* where the gated read of the token before goes, once there is one */
  float out = 0.0f, gate = 0.0f;            /* that token's read-out before its shuffles, and its gate */
  __syncthreads(); /* chunk 0 is in */
#pragma unroll 1
  for (uint32_t c = 0; c < chunks; c++) {
    const float* const buf = sm + (c & 1u) * kRunChunk * kRunTok;
    const uint32_t n = end(c) - first(c);
    float4 K[kRunVecs][kRunElems / 4u], h = *(const float4*)(buf + kRunHead);
    float v[kRunVecs];
    auto load = [&](const float* tok, uint32_t j, uint32_t i) { K[j][i] = *(const float4*)(tok + j * kRunKey + 16u * i + 4u * part); };
    auto load_v = [&](const float* tok, uint32_t j) { v[j] = tok[kRunVals + j * kRunRows + row]; };
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) load(buf, 0, i), load(buf, 1, i);
    load_v(buf, 0), load_v(buf, 1), load_v(buf, 2);
#pragma unroll kRunUnroll
    for (uint32_t t = 0; t < n; t++) {
      const float* const tok = buf + t * kRunTok;
      const float* const next = buf + min(t + 1u, n - 1u) * kRunTok;
      /* Six of the 36 loads behind each of a token's six shuffles: k̂_3, q̂ and the gate of this token, the rest of the next. */
      auto fill = [&](uint32_t s) {
#pragma unroll
        for (uint32_t l = 6u * s; l < 6u * s + 6u; l++) {
          if (l < 8u) load(tok, 2, l);
          else if (l < 16u) load(tok, 3, l - 8u);
          else if (l < 24u) load(next, 0, l - 16u);
          else if (l < 32u) load(next, 1, l - 24u);
          else if (l < 35u) load_v(next, l - 32u);
          else load_v(tok, 3);
        }
      };
      /* Decay once per token, before the updates. */
#pragma unroll
      for (uint32_t m = 0; m < kRunElems; m++) S[m] = __fmul_rn(S[m], h.x);
#pragma unroll
      for (uint32_t j = 0; j < kRunNh; j++) {
        const float vj = v[j], beta = j == 0 ? h.y : j == 1u ? h.z : h.w;
        float sk = run_part(S, K[j]);
#pragma unroll
        for (uint32_t l = 0; l < 2u; l++) { /* the two levels of the sums between lanes: parts 2 apart, then 1 */
          const float a = __shfl_xor_sync(0xFFFFFFFFu, sk, 16 >> l), b = j == 0 ? __shfl_xor_sync(0xFFFFFFFFu, out, 16 >> l) : 0.0f;
          fill(2u * j + l);
          sk = __fadd_rn(sk, a);
          if (j == 0) out = __fadd_rn(out, b);
        }
        const float vp = __fmul_rn(__fsub_rn(vj, sk), beta);
#pragma unroll
        for (uint32_t m = 0; m < kRunElems; m++) S[m] = __fmaf_rn(vp, ((const float*)K[j])[m], S[m]);
        if (j == 0) {
          if (part == 0 && c + t > 0) *(read - p.rech) = __fmul_rn(out, gate);
          read += p.rech;
        }
      }
      h = *(const float4*)(next + kRunHead);
      /* The read uses the state after all updates; the output gate comes before the norm. */
      out = run_part(S, K[3]);
      gate = v[3];
    }
    if (((p.start_position + end(c)) & 63u) == 0) {
      uint8_t* const dst = gdp_dst(p, g, end(c) - 1u);
      if (dst != nullptr) store(dst, S);
    }
    __syncthreads(); /* chunk c is used up, chunk c + 1 is in */
  }
#pragma unroll
  for (int o = 16; o >= 8; o >>= 1) out = __fadd_rn(out, __shfl_xor_sync(0xFFFFFFFFu, out, o));
  if (part == 0) *(read - p.rech) = __fmul_rn(out, gate);
  store(gdp_entry(p, g, p.ring_out), S);
}

SpkStatus launch_prefill(SpkRt* rt, GdpP p, const char* fam) {
  SPK_REQUIRE(rt, p.rows > 0 && p.heads > 0 && p.dk > 0 && p.dv > 0 && p.nh > 0 && p.d > 0, "%s: empty geometry", fam);
  SPK_REQUIRE(rt, p.u && p.x && p.out && p.decay_beta && p.conv && p.decay_params && p.o_norm && p.slot, "%s: null buffer", fam);
  SPK_REQUIRE(rt, p.rec, "%s: the CUDA mixer needs the records scratch (heads × rows × record floats)", fam);
  p.tpr = p.dk / kEpt;
  const uint32_t threads = (uint32_t)spk_up((uint64_t)p.dv * p.tpr, 32);
  if (p.dk % kEpt != 0 || (p.tpr & (p.tpr - 1u)) != 0 || p.tpr > 32u || threads > kScanThreads || p.ring_offset % 4u != 0 || ((uintptr_t)p.rec & 3u) != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: key dimension %u, value dimension %u or state alignment is outside what the kernel handles", fam, p.dk, p.dv);
  if (p.d % 2u != 0 || p.dk > 32u * kPrepChunks || (((uintptr_t)p.x | (uintptr_t)p.decay_beta) & 3u) != 0 || ((uintptr_t)p.conv & 7u) != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: d_model %u is odd, or x, decay_beta or the conv weights are not aligned for word loads", fam, p.d);
  p.tpr_log2 = 0;
  while ((1u << p.tpr_log2) < p.tpr) p.tpr_log2++;
  p.qd = p.heads * p.dk;
  p.kd = p.heads * p.nh * p.dk;
  p.od = p.heads * p.dv;
  p.ch = p.qd + p.kd + p.heads * p.nh * p.dv;
  p.width = p.ch + p.od;
  p.s_bytes = (uint64_t)p.heads * p.dv * p.dk * 4u;
  p.qscale = 1.0f / sqrtf((float)p.dk);
  p.koff = (p.nh + 1u + 3u) & ~3u;
  p.voff = p.koff + p.nh * p.dk;
  p.qoff = p.voff + p.nh * p.dv;
  p.rech = p.qoff + p.dk;
  const uint32_t items = p.rows * (p.nh + 1u);
  /* A window of 16 rows or more takes its gates from k_gdp_gates. */
  p.gated = p.rows >= 16u ? 1u : 0u;
  if (p.gated) {
    spk_launch(rt, k_gdp_gates, dim3((p.heads * (p.nh + 1u) + kGateOuts - 1u) / kGateOuts, (p.rows + kGateRows - 1u) / kGateRows), kPrepWarps * 32u, 0, p);
    SPK_TRY(spk_launched(rt, "K10 gdp_prefill_gates"));
  }
  const uint32_t parts = 4u; /* 2: 7.7 ms per window of 5,961 tokens, 4: 6.2, 8: 6.4 (cp.async ring) */
  /* Records are loaded, or copied with cp.async, by 16 bytes and the gates by 4: a buffer that is not aligned for that takes k_gdp_scan. */
  const bool aligned = p.rech % 4u == 0 && p.ch % 2u == 0 && p.width % 2u == 0 && (p.dv / parts) % 2u == 0 &&
                       ((uintptr_t)p.rec & 15u) == 0 && ((uintptr_t)p.u & 3u) == 0;
  if (aligned && p.gated && p.dk == kRunKey && p.nh == kRunNh && p.dv % kRunRows == 0) {
    static bool allowed = false;
    if (!allowed) {
      SPK_CUDA(rt, cudaFuncSetAttribute(k_gdp_prep_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kRunSmem));
      allowed = true;
    }
    spk_launch(rt, k_gdp_prep_scan, dim3(p.heads, p.dv / kRunRows), 256, kRunSmem, p);
    SPK_TRY(spk_launched(rt, "K10 gdp_prefill_prep_scan"));
    p.windows = 1u;
    spk_launch(rt, k_gdp_norm, dim3(p.heads, (p.rows + 7u) / 8u), 256, 0, p);
    return spk_launched(rt, "K10 gdp_prefill_norm");
  }
  if (p.gated) {
    const uint64_t all = (uint64_t)items * p.heads;
    spk_launch(rt, k_gdp_prep_rows, (uint32_t)((all + kPrepWarps - 1u) / kPrepWarps), kPrepWarps * 32u, 0, p);
  } else {
    spk_launch(rt, k_gdp_prep, dim3(p.heads, items < 16384u ? items : 16384u), kPrepWarps * 32u, 0, p);
  }
  SPK_TRY(spk_launched(rt, "K10 gdp_prefill_prep"));
  /* Another geometry: blocks of dv/parts rows per head (two such blocks share an SM), and the norm as its own launch. */
  const uint32_t part_threads = (uint32_t)spk_up((uint64_t)(p.dv / parts) * p.tpr, 32);
  if (aligned && p.rows >= 16u && p.dv % parts == 0 && p.dv / parts <= 64u && p.nh <= kScanMaxNh && part_threads <= kScanThreads / 2u) {
    spk_launch(rt, k_gdp_scan_rows, dim3(p.heads, parts), part_threads, scan_rows_smem(p.rech, p.dv / parts), p);
    SPK_TRY(spk_launched(rt, "K10 gdp_prefill_scan"));
    spk_launch(rt, k_gdp_norm, dim3(p.heads, (p.rows + 7u) / 8u), 256, 0, p);
    return spk_launched(rt, "K10 gdp_prefill_norm");
  }
  spk_launch(rt, k_gdp_scan, p.heads, threads, 0, p);
  return spk_launched(rt, "K10 gdp_prefill_scan");
}

}  // namespace

/* Record floats per (head, token): what `records` must hold is heads × rows × this × 4 bytes. */
extern "C" SpkStatus spk_k_gdp_prefill(SpkRt* rt, const SpkGdpPrefillArgs* a) {
  SPK_ARGS(rt, a, "K10");
  GdpP p = {};
  p.u = (const uint16_t*)a->u;
  p.x = (const uint16_t*)a->x;
  p.out = (uint16_t*)a->out;
  p.rec = (float*)a->records;
  p.decay_beta = (const uint16_t*)a->decay_beta;
  p.conv = (const uint16_t*)a->conv;
  p.decay_params = (const uint16_t*)a->decay_params;
  p.o_norm = (const uint16_t*)a->o_norm_weight;
  p.slot = a->slot;
  p.bitmap = a->checkpoint_bitmap;
  p.ckpt = (uint8_t*)a->checkpoint_out;
  p.ring_offset = a->ring_offset;
  p.start_position = a->start_position;
  p.ring_in = a->ring_in;
  p.ring_out = a->ring_out;
  p.rows = a->rows;
  p.heads = a->heads;
  p.dk = a->key_dim;
  p.dv = a->value_dim;
  p.nh = a->householder;
  p.d = a->d_model;
  return launch_prefill(rt, p, "K10");
}

/* k09_gdp.cu — K09 gdp_decode and K10 gdp_prefill: the gated delta-product mixer
 * (CUDA_KERNELS.md K09/K10; sparkplug-core::reference::k09 is the oracle).
 *
 * Both entry points launch the same two kernels with the same thread-to-element mapping, so no
 * floating-point operation depends on which path ran: a state reached by prefill is bit-identical
 * to the one decode reaches (P-11). They differ only in where states are loaded and stored.
 *
 *   k_gdp_prep  parallel over tokens. One block of eight warps per (head, token, role): role 0
 *               computes the decay exp(g) and q̂, role j+1 computes β_j, k̂_j and v_j. Writes the
 *               record. The gate's dot product over d is eight segments, one per warp, read as
 *               whole lines and added in segment order; the vectors are 32-channel chunks, one
 *               per warp. A single warp would be served one line at a time (M1_NOTES.md §5.2).
 *   k_gdp_scan  one block per head, sequential over tokens: the recurrence with the state in
 *               registers, the state stores, then, for all tokens in parallel, the conv windows
 *               of the stored states and the gated RMSNorm. A state row of dk values belongs to
 *               dk/8 threads, and thread `part` of them holds the values part, part + dk/8, …:
 *               one load instruction of a warp then reads 16 consecutive values of each of its
 *               rows, half a line, instead of one value from each of 32 places (M1_NOTES.md §5.2).
 *
 * Record of one (head, token), f32:   e | β[nh] | pad to 4 | k̂[nh][dk] | v[nh][dv] | q̂[dk]
 * (24 × 708 × 4 B = 67,968 B per token for NemoChonk-Nano). Once the scan has consumed v_0 its
 * slot holds the gated read y[dv], the input of the norm phase.
 *
 * Operation order is fixed with __fmaf_rn / __fmul_rn / __fadd_rn. Sums are trees (per lane, then
 * across lanes), so values differ from the reference's sequential sums by rounding only. The conv
 * is exact: products of two BF16 values are exact in FP32.
 *
 * Lever L3 (spk_m2_gdp_decode_factor, l3_gdp_factor.cu) is this file's scan instantiated with
 * kFactor = true: it loads its start state as the full entry ring_base − commit_row with the
 * factor entries after it replayed (k09_gdp.cuh), stores row 0 in full and later rows as the
 * factors k̂ | v' | e of their update, and stores nothing for a padding entry. The kFactor = false
 * instantiation is K09 as it was; every difference sits behind `if constexpr (kFactor)`.
 */
#include "k09_gdp.cuh"

namespace {

using gdp::kEpt;
using gdp::kScanThreads;
const uint32_t kPrepWarps = 8;   /* warps of a prep block: segments of the gate's dot product */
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
  const SpkStepCtl* ctl;         /* decode: ring_base */
  const SpkSlotView* slot;
  const uint64_t* bitmap;        /* prefill: 128 grid positions, may be null */
  uint8_t* ckpt;                 /* prefill: checkpoint buffer, may be null */
  uint64_t ring_offset, start_position, s_bytes;
  float qscale;
  uint32_t ring_in, ring_out, decode;
  uint32_t rows, heads, dk, dv, nh, d;
  uint32_t width, ch, qd, kd, od;      /* row of u; conv channels; q and k channel counts; out row */
  uint32_t koff, voff, qoff, rech;     /* record layout */
  uint32_t tpr, tpr_log2;              /* threads per state row */
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

/* Sum over the aligned group of `n` lanes (a power of two) this lane belongs to. */
__device__ __forceinline__ float group_sum(float v, uint32_t n) {
  for (uint32_t o = n >> 1; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

/* A thread's share of a row's dot product: four chains over its kEpt elements. */
__device__ __forceinline__ float dot_part(const float* s, const float* k) {
  float a0 = __fmul_rn(s[0], k[0]), a1 = __fmul_rn(s[1], k[1]), a2 = __fmul_rn(s[2], k[2]), a3 = __fmul_rn(s[3], k[3]);
#pragma unroll
  for (int i = 4; i < (int)kEpt; i += 4) {
    a0 = __fmaf_rn(s[i], k[i], a0);
    a1 = __fmaf_rn(s[i + 1], k[i + 1], a1);
    a2 = __fmaf_rn(s[i + 2], k[i + 2], a2);
    a3 = __fmaf_rn(s[i + 3], k[i + 3], a3);
  }
  return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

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
  g.base = (p.decode ? p.ctl->ring_base : p.ring_in) % g.entries;
  g.lo = g.hi = 0;
  if (!p.decode && p.bitmap && p.ckpt) {
    g.lo = p.bitmap[0];
    g.hi = p.bitmap[1];
  }
  g.first_grid = (p.start_position / 64u + 1u) * 64u;
  return g;
}

__device__ __forceinline__ uint8_t* gdp_entry(const GdpP& p, const GdpRing& g, uint32_t entry) {
  return g.ring + (uint64_t)(entry % g.entries) * g.stride + p.ring_offset;
}

/* Where the state after row r goes, or null. Decode: the next ring entry, every row. Prefill: the
 * k-th record of the checkpoint buffer when the position is a requested grid position. */
__device__ __forceinline__ uint8_t* gdp_dst(const GdpP& p, const GdpRing& g, uint32_t r) {
  if (p.decode) return gdp_entry(p, g, g.base + 1u + r);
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
  float c = __fmul_rn(gdp_tap(p, win, i, r), bf16_to_f32((uint16_t)cw));
  c = __fmaf_rn(gdp_tap(p, win, i, r + 1u), bf16_to_f32((uint16_t)(cw >> 16)), c);
  c = __fmaf_rn(gdp_tap(p, win, i, r + 2u), bf16_to_f32((uint16_t)(cw >> 32)), c);
  c = __fmaf_rn(bf16_to_f32(p.u[(uint64_t)r * p.width + i]), bf16_to_f32((uint16_t)(cw >> 48)), c);
  return siluf(c);
}

__global__ void __launch_bounds__(kPrepWarps * 32) k_gdp_prep(GdpP p) {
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
    for (uint32_t it = s * per; it < min((s + 1u) * per, iters); it++) {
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
        const float t = __fadd_rn(tot, bf16_to_f32(p.decay_params[p.heads + hh]));
        const float sp = t > 20.0f ? t : log1pf(expf(t));
        gate = expf(__fmul_rn(-expf(bf16_to_f32(p.decay_params[hh])), sp));
      } else {
        gate = sigmoidf(tot);
      }
      if (lane == 0) rec[w] = gate;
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

__device__ __forceinline__ void gdp_store(uint8_t* dst, uint64_t soff, uint32_t tpr, const float* S) {
  float* s = (float*)(dst + soff);
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) s[i * tpr] = S[i];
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

template <bool kFactor>
__global__ void __launch_bounds__(kScanThreads) k_gdp_scan(GdpP p) {
  const uint32_t tid = threadIdx.x, hh = blockIdx.x, lane = tid & 31u;
  const uint32_t row = tid >> p.tpr_log2, part = tid & (p.tpr - 1u);
  /* Threads past the last row (block sizes are whole warps) run on row 0 and store nothing: every
   * lane takes part in the shuffles. */
  const bool live = row < p.dv;
  const uint32_t arow = live ? row : 0u, tpr = p.tpr; /* the thread's elements: part + i · tpr */
  const GdpRing g = gdp_ring(p);
  const uint8_t* src = gdp_entry(p, g, g.base);
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + part) * 4u;
  float S[kEpt];
  /* Factor commit: whether this launch stores (not a padding entry, and a ring the step fits),
   * and the factor record of the current row's destination. */
  bool store = true;
  const uint64_t hoff = gdp::head_share(hh, p.dk, p.dv);
  if constexpr (kFactor) {
    const uint32_t cr = p.ctl->commit_row;
    /* rows ≤ entries − 1 keeps the base entry (the conv source) out of the destinations; a
     * chain depth c ≤ entries − 2 is one a step of this ring can have left. */
    const bool fits = g.entries >= 2u && p.rows <= g.entries - 1u && cr <= g.entries - 2u;
    store = fits && (p.ctl->flags_in & SPK_CTL_IN_PADDING) == 0u;
    if (!fits && hh == 0u && tid == 0u) atomicOr((uint32_t*)&p.ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
    /* The full entry F = base − c, then the factor entries F + 1 … base in order. */
    const uint32_t c = fits ? cr : 0u, full = g.base + g.entries - c;
    const float* s = (const float*)(gdp_entry(p, g, full) + soff);
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = s[i * tpr];
    for (uint32_t t = 1; t <= c; t++) gdp::replay(S, (const float*)(gdp_entry(p, g, full + t) + hoff), arow, part, tpr, p.dk, p.dv, p.nh);
    /* Every ring load of this block precedes its first ring store: the destinations may be the
     * sources. Other blocks own other heads' shares and channels, so the block is the scope. */
    __syncthreads();
  } else {
    const float* s = (const float*)(src + soff);
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = s[i * tpr];
  }
  float* const rec0 = p.rec + (uint64_t)hh * p.rows * p.rech;
  float* rec = rec0;
  const uint16_t* gate = p.u + p.ch + hh * p.dv + arow;
  for (uint32_t r = 0; r < p.rows; r++, rec += p.rech, gate += p.width) {
    /* Decay once per token, before the updates. */
    const float e = rec[0];
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
    float* fac = nullptr; /* factor commit, row r ≥ 1: this head's record k̂[nh][dk] | v'[nh][dv] | e */
    if constexpr (kFactor) {
      if (store && r > 0u) fac = (float*)(gdp_dst(p, g, r) + hoff);
      if (fac != nullptr && tid == 0u) fac[(uint64_t)p.nh * (p.dk + p.dv)] = e;
    }
    for (uint32_t j = 0; j < p.nh; j++) {
      const float* kp = rec + p.koff + j * p.dk + part;
      float k[kEpt];
#pragma unroll
      for (uint32_t i = 0; i < kEpt; i++) k[i] = kp[i * tpr];
      const float sk = group_sum(dot_part(S, k), tpr);
      const float vp = __fmul_rn(__fsub_rn(rec[p.voff + j * p.dv + arow], sk), rec[1u + j]);
#pragma unroll
      for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, k[i], S[i]);
      if constexpr (kFactor) {
        if (fac != nullptr) {
          /* v' of every row (the group's lanes hold the same value), k̂ from row 0's threads. */
          if (live && part == 0u) fac[p.nh * p.dk + j * p.dv + arow] = vp;
          if (row == 0u) {
#pragma unroll
            for (uint32_t i = 0; i < kEpt; i++) fac[j * p.dk + part + i * tpr] = k[i];
          }
        }
      }
    }
    /* The read uses the state after all updates; the output gate comes before the norm. */
    const float* qp = rec + p.qoff + part;
    float q[kEpt];
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) q[i] = qp[i * tpr];
    const float o = group_sum(dot_part(S, q), tpr);
    if (live && part == 0) rec[p.voff + arow] = __fmul_rn(o, siluf(bf16_to_f32(*gate)));
    if constexpr (kFactor) {
      if (store && r == 0u && live) gdp_store(gdp_dst(p, g, 0u), soff, tpr, S);
    } else {
      uint8_t* dst = gdp_dst(p, g, r);
      if (dst != nullptr && live) gdp_store(dst, soff, tpr, S);
    }
  }
  uint8_t* const last = p.decode ? nullptr : gdp_entry(p, g, p.ring_out);
  if (last != nullptr && live) gdp_store(last, soff, tpr, S);
  __syncthreads();

  /* Conv windows of every stored state (factor commit: of every row, unless nothing is stored). */
  const uint32_t kc = p.nh * p.dk, hch = p.dk + kc + p.nh * p.dv;
  const uint16_t* swin = (const uint16_t*)(src + p.s_bytes);
  const uint32_t first = p.decode ? 0u : (uint32_t)((64u - ((p.start_position + 1u) & 63u)) & 63u);
  const uint32_t step = p.decode ? 1u : 64u;
  for (uint32_t c = tid; c < hch; c += blockDim.x) {
    const uint32_t i = c < p.dk ? hh * p.dk + c : c < p.dk + kc ? p.qd + hh * kc + (c - p.dk) : p.qd + p.kd + hh * p.nh * p.dv + (c - p.dk - kc);
    const uint16_t s1 = swin[(uint64_t)i * 3u + 1u], s2 = swin[(uint64_t)i * 3u + 2u];
    for (uint32_t r = first; r < p.rows; r += step) {
      if constexpr (kFactor) {
        if (!store) break;
      }
      uint8_t* dst = gdp_dst(p, g, r);
      if (dst != nullptr) gdp_put_window(p, dst, i, r, s1, s2);
    }
    if (last != nullptr) gdp_put_window(p, last, i, p.rows - 1u, s1, s2);
  }

  /* Gated per-head RMSNorm (eps 1e-5), one warp per token. */
  const float* y0 = rec0 + p.voff;
  const uint16_t* on = p.o_norm + hh * p.dv;
  for (uint32_t t = tid >> 5; t < p.rows; t += blockDim.x >> 5) {
    const float* y = y0 + (uint64_t)t * p.rech;
    float ss = 0.0f;
    for (uint32_t a = lane; a < p.dv; a += 32u) ss = __fmaf_rn(y[a], y[a], ss);
    ss = warp_sum(ss);
    const float rinv = 1.0f / sqrtf(__fadd_rn(ss / (float)p.dv, 1e-5f));
    uint16_t* o = p.out + (uint64_t)t * p.od + hh * p.dv;
    for (uint32_t a = lane; a < p.dv; a += 32u) o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rinv), bf16_to_f32(on[a])));
  }
}

SpkStatus launch_gdp(SpkRt* rt, GdpP p, const char* fam, bool factor = false) {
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
  k_gdp_prep<<<dim3(p.heads, items < 16384u ? items : 16384u), kPrepWarps * 32u, 0, rt->stream>>>(p);
  SPK_TRY(spk_launched(rt, factor ? "L3 gdp_decode_factor prep" : p.decode ? "K09 gdp prep" : "K10 gdp_prefill_prep"));
  if (factor) {
    k_gdp_scan<true><<<p.heads, threads, 0, rt->stream>>>(p);
    return spk_launched(rt, "L3 gdp_decode_factor scan");
  }
  k_gdp_scan<false><<<p.heads, threads, 0, rt->stream>>>(p);
  return spk_launched(rt, p.decode ? "K09 gdp scan" : "K10 gdp_prefill_scan");
}

}  // namespace

SpkStatus spk_gdp_decode_launch(SpkRt* rt, const SpkGdpDecodeArgs* a, bool factor, const char* fam) {
  SPK_REQUIRE(rt, a->ctl, "%s: null ctl", fam);
  GdpP p = {};
  p.u = (const uint16_t*)a->u;
  p.x = (const uint16_t*)a->x;
  p.out = (uint16_t*)a->out;
  p.rec = (float*)a->records;
  p.decay_beta = (const uint16_t*)a->decay_beta;
  p.conv = (const uint16_t*)a->conv;
  p.decay_params = (const uint16_t*)a->decay_params;
  p.o_norm = (const uint16_t*)a->o_norm_weight;
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.ring_offset = a->ring_offset;
  p.decode = 1;
  p.rows = a->rows;
  p.heads = a->heads;
  p.dk = a->key_dim;
  p.dv = a->value_dim;
  p.nh = a->householder;
  p.d = a->d_model;
  return launch_gdp(rt, p, fam, factor);
}

/* Record floats per (head, token): what `records` must hold is heads × rows × this × 4 bytes. */
extern "C" SpkStatus spk_k_gdp_decode(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  SPK_ARGS(rt, a, "K09");
  return spk_gdp_decode_launch(rt, a, false, "K09");
}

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
  return launch_gdp(rt, p, "K10");
}

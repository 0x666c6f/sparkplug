/* k09_gdp.cu — K09 gdp_decode and K10 gdp_prefill: the gated delta-product mixer
 * (CUDA_KERNELS.md K09/K10; sparkplug-core::reference::k09 is the oracle).
 *
 * Both entry points launch the same two kernels with the same thread-to-element mapping, so no
 * floating-point operation depends on which path ran: a state reached by prefill is bit-identical
 * to the one decode reaches (P-11). They differ only in where states are loaded and stored.
 *
 *   k_gdp_prep  parallel over tokens. One warp per (token, role) of a head: role 0 computes the
 *               decay exp(g) and q̂, role j+1 computes β_j, k̂_j and v_j. Writes the record.
 *   k_gdp_scan  one block per head, sequential over tokens: the recurrence with the state in
 *               registers (16 elements per thread), the state stores, then, for all tokens in
 *               parallel, the conv windows of the stored states and the gated RMSNorm.
 *
 * Record of one (head, token), f32:   e | β[nh] | pad to 4 | k̂[nh][dk] | v[nh][dv] | q̂[dk]
 * (24 × 708 × 4 B = 67,968 B per token for NemoChonk-Nano). Once the scan has consumed v_0 its
 * slot holds the gated read y[dv], the input of the norm phase.
 *
 * Operation order is fixed with __fmaf_rn / __fmul_rn / __fadd_rn. Sums are trees (per lane, then
 * across lanes), so values differ from the reference's sequential sums by rounding only. The conv
 * is exact: products of two BF16 values are exact in FP32.
 */
#include "common.cuh"

namespace {

const uint32_t kEpt = 16;        /* state elements per thread */
const uint32_t kScanThreads = 512;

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

__device__ __forceinline__ float dot16(const float* s, const float* k) {
  float a0 = __fmul_rn(s[0], k[0]), a1 = __fmul_rn(s[1], k[1]), a2 = __fmul_rn(s[2], k[2]), a3 = __fmul_rn(s[3], k[3]);
#pragma unroll
  for (int i = 4; i < 16; i += 4) {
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

/* Causal conv (kernel 4) of channel i at row r, then SiLU. */
__device__ __forceinline__ float conv_silu(const GdpP& p, const uint16_t* win, uint32_t i, uint32_t r) {
  const uint16_t* cw = p.conv + (uint64_t)i * 4u;
  float c = __fmul_rn(gdp_tap(p, win, i, r), bf16_to_f32(cw[0]));
  c = __fmaf_rn(gdp_tap(p, win, i, r + 1u), bf16_to_f32(cw[1]), c);
  c = __fmaf_rn(gdp_tap(p, win, i, r + 2u), bf16_to_f32(cw[2]), c);
  c = __fmaf_rn(bf16_to_f32(p.u[(uint64_t)r * p.width + i]), bf16_to_f32(cw[3]), c);
  return siluf(c);
}

__global__ void __launch_bounds__(256) k_gdp_prep(GdpP p) {
  const uint32_t lane = threadIdx.x & 31u, hh = blockIdx.x;
  const uint32_t roles = p.nh + 1u, items = p.rows * roles, nwb = blockDim.x >> 5;
  const GdpRing g = gdp_ring(p);
  const uint16_t* win = (const uint16_t*)(gdp_entry(p, g, g.base) + p.s_bytes);
  for (uint32_t item = blockIdx.y * nwb + (threadIdx.x >> 5); item < items; item += gridDim.y * nwb) {
    const uint32_t r = item / roles, w = item - r * roles;
    float* rec = p.rec + ((uint64_t)hh * p.rows + r) * p.rech;
    /* The gate of this role: decay (role 0) or β_j, from decay_beta · x in FP32. */
    const uint16_t* xr = p.x + (uint64_t)r * p.d;
    const uint16_t* wr = p.decay_beta + (uint64_t)(w == 0 ? hh : p.heads + hh * p.nh + (w - 1u)) * p.d;
    float acc = 0.0f;
    for (uint32_t i = lane; i < p.d; i += 32u) acc = __fmaf_rn(bf16_to_f32(wr[i]), bf16_to_f32(xr[i]), acc);
    acc = warp_sum(acc);
    float gate;
    if (w == 0) {
      const float t = __fadd_rn(acc, bf16_to_f32(p.decay_params[p.heads + hh]));
      const float sp = t > 20.0f ? t : log1pf(expf(t));
      gate = expf(__fmul_rn(-expf(bf16_to_f32(p.decay_params[hh])), sp));
    } else {
      gate = sigmoidf(acc);
    }
    if (lane == 0) rec[w] = gate;
    /* The vector of this role: q̂ (role 0) or k̂_j; the L2 epsilon is inside the square root. */
    const uint32_t base = w == 0 ? hh * p.dk : p.qd + (hh * p.nh + (w - 1u)) * p.dk;
    float* dst = rec + (w == 0 ? p.qoff : p.koff + (w - 1u) * p.dk);
    float ss = 0.0f;
    for (uint32_t e = lane; e < p.dk; e += 32u) {
      const float c = conv_silu(p, win, base + e, r);
      dst[e] = c;
      ss = __fmaf_rn(c, c, ss);
    }
    ss = warp_sum(ss);
    const float rinv = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));
    for (uint32_t e = lane; e < p.dk; e += 32u) {
      float v = __fmul_rn(dst[e], rinv);
      if (w == 0) v = __fmul_rn(v, p.qscale);
      dst[e] = v;
    }
    if (w != 0) {
      const uint32_t vb = p.qd + p.kd + (hh * p.nh + (w - 1u)) * p.dv;
      float* vd = rec + p.voff + (w - 1u) * p.dv;
      for (uint32_t e = lane; e < p.dv; e += 32u) vd[e] = conv_silu(p, win, vb + e, r);
    }
  }
}

__device__ __forceinline__ void gdp_store(uint8_t* dst, uint64_t soff, const float* S) {
  float* s = (float*)(dst + soff);
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) s[i] = S[i];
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

__global__ void __launch_bounds__(kScanThreads) k_gdp_scan(GdpP p) {
  const uint32_t tid = threadIdx.x, hh = blockIdx.x, lane = tid & 31u;
  const uint32_t row = tid >> p.tpr_log2, part = tid & (p.tpr - 1u);
  /* Threads past the last row (block sizes are whole warps) run on row 0 and store nothing: every
   * lane takes part in the shuffles. */
  const bool live = row < p.dv;
  const uint32_t arow = live ? row : 0u, eo = part * kEpt;
  const GdpRing g = gdp_ring(p);
  const uint8_t* src = gdp_entry(p, g, g.base);
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + eo) * 4u;
  float S[kEpt];
  {
    const float* s = (const float*)(src + soff);
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = s[i];
  }
  float* const rec0 = p.rec + (uint64_t)hh * p.rows * p.rech;
  float* rec = rec0;
  const uint16_t* gate = p.u + p.ch + hh * p.dv + arow;
  for (uint32_t r = 0; r < p.rows; r++, rec += p.rech, gate += p.width) {
    /* Decay once per token, before the updates. */
    const float e = rec[0];
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
    for (uint32_t j = 0; j < p.nh; j++) {
      const float* kp = rec + p.koff + j * p.dk + eo;
      float k[kEpt];
#pragma unroll
      for (uint32_t i = 0; i < kEpt; i++) k[i] = kp[i];
      const float sk = group_sum(dot16(S, k), p.tpr);
      const float vp = __fmul_rn(__fsub_rn(rec[p.voff + j * p.dv + arow], sk), rec[1u + j]);
#pragma unroll
      for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, k[i], S[i]);
    }
    /* The read uses the state after all updates; the output gate comes before the norm. */
    const float* qp = rec + p.qoff + eo;
    float q[kEpt];
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) q[i] = qp[i];
    const float o = group_sum(dot16(S, q), p.tpr);
    if (live && part == 0) rec[p.voff + arow] = __fmul_rn(o, siluf(bf16_to_f32(*gate)));
    uint8_t* dst = gdp_dst(p, g, r);
    if (dst != nullptr && live) gdp_store(dst, soff, S);
  }
  uint8_t* const last = p.decode ? nullptr : gdp_entry(p, g, p.ring_out);
  if (last != nullptr && live) gdp_store(last, soff, S);
  __syncthreads();

  /* Conv windows of every stored state. */
  const uint32_t kc = p.nh * p.dk, hch = p.dk + kc + p.nh * p.dv;
  const uint16_t* swin = (const uint16_t*)(src + p.s_bytes);
  const uint32_t first = p.decode ? 0u : (uint32_t)((64u - ((p.start_position + 1u) & 63u)) & 63u);
  const uint32_t step = p.decode ? 1u : 64u;
  for (uint32_t c = tid; c < hch; c += blockDim.x) {
    const uint32_t i = c < p.dk ? hh * p.dk + c : c < p.dk + kc ? p.qd + hh * kc + (c - p.dk) : p.qd + p.kd + hh * p.nh * p.dv + (c - p.dk - kc);
    const uint16_t s1 = swin[(uint64_t)i * 3u + 1u], s2 = swin[(uint64_t)i * 3u + 2u];
    for (uint32_t r = first; r < p.rows; r += step) {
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

SpkStatus launch_gdp(SpkRt* rt, GdpP p, const char* fam) {
  SPK_REQUIRE(rt, p.rows > 0 && p.heads > 0 && p.dk > 0 && p.dv > 0 && p.nh > 0 && p.d > 0, "%s: empty geometry", fam);
  SPK_REQUIRE(rt, p.u && p.x && p.out && p.decay_beta && p.conv && p.decay_params && p.o_norm && p.slot, "%s: null buffer", fam);
  SPK_REQUIRE(rt, p.rec, "%s: the CUDA mixer needs the records scratch (heads × rows × record floats)", fam);
  p.tpr = p.dk / kEpt;
  const uint32_t threads = (uint32_t)spk_up((uint64_t)p.dv * p.tpr, 32);
  if (p.dk % kEpt != 0 || (p.tpr & (p.tpr - 1u)) != 0 || p.tpr > 32u || threads > kScanThreads || p.ring_offset % 4u != 0 || ((uintptr_t)p.rec & 3u) != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: key dimension %u, value dimension %u or state alignment is outside what the kernel handles", fam, p.dk, p.dv);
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
  const uint32_t nwb = items < 8u ? items : 8u;
  const uint32_t cap = (uint32_t)rt->sm_count * 8u / p.heads + 1u;
  uint32_t by = (items + nwb - 1u) / nwb;
  if (by > cap) by = cap;
  k_gdp_prep<<<dim3(p.heads, by), nwb * 32u, 0, rt->stream>>>(p);
  SPK_TRY(spk_launched(rt, p.decode ? "K09 gdp prep" : "K10 gdp_prefill_prep"));
  k_gdp_scan<<<p.heads, threads, 0, rt->stream>>>(p);
  return spk_launched(rt, p.decode ? "K09 gdp scan" : "K10 gdp_prefill_scan");
}

}  // namespace

/* Record floats per (head, token): what `records` must hold is heads × rows × this × 4 bytes. */
extern "C" SpkStatus spk_k_gdp_decode(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  SPK_ARGS(rt, a, "K09");
  SPK_REQUIRE(rt, a->ctl, "K09: null ctl");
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
  return launch_gdp(rt, p, "K09");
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

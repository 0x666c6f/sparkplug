/* k09_decode.cu — K09 gdp_decode over the windows of a step (CUDA_KERNELS.md K09;
 * sparkplug-core::reference::k09 is the oracle).
 *
 * One block per (head, entry) computes the whole mixer of its head for the entry's rows: the
 * gates, the conv vectors and their norms, the recurrence, the state stores and the gated RMSNorm.
 * A window has a few rows, so what bounds the mixer is not arithmetic but round trips to memory,
 * and one launch takes three: the control block; everything it leads to (the state, the conv
 * window, factor records) beside the weights; then u and x. Only the last waits for the grid
 * before this one. Vectors pass from phase to phase through shared memory, where the launches of
 * a prefill window (k10_prefill.cu) pass them through the records buffer.
 *
 * Before the wait the block reads two things kernels do write: the control block, whose fields
 * used here are K14's, and the ring, which K09 itself, K10 and a restored checkpoint write. None
 * of them is ever the grid right before a K09 (its u is a K03's output), so they are complete
 * when this grid can start.
 *
 * Every floating-point operation, and the order of every sum, is that of the prefill kernels, so
 * a state reached by decode is bit-identical to the one prefill reaches (P-11).
 *
 * Factor commit (SPK_GDP_FACTOR_COMMIT) stores a row's state update instead of its state unless
 * SpkStepCtl::stores_full says otherwise: e, the k̂_j and the v'_j the recurrence computed. The
 * start state is then the last full entry with the records after it replayed: the __fmul_rn and
 * __fmaf_rn of the recurrence on the values it used, in its order, so the same bits. The ring's
 * size lives in device memory: a step it cannot hold stores nothing and raises NUMERIC_FAULT.
 */
#include "k09_gdp.cuh"

namespace {

using namespace gdp;

const uint32_t kMaxRows = 8;             /* rows of an entry's window (SpkStepCtl.window_ids) */
const uint32_t kMaxChain = kMaxRows - 1; /* factor records before a start state: a commit row at most */
const uint32_t kSmemLimit = 101376;

/* Byte offsets of a block's arrays in its shared memory. The gates' weights and x are the largest
 * and the first a block is done with. A window of more than three rows has no room for everything
 * at once: seg, vec and rinv then take the place of gate_w and x (GdpStepP::reuse), and past six
 * rows the factor records lie where x will be (GdpStepP::fac_n). */
struct StepSmem {
  uint32_t win;      /* [hch][3] bf16: the source state's conv window */
  uint32_t conv;     /* [hch][4] bf16 */
  uint32_t o_norm;   /* [dv] bf16 */
  uint32_t u;        /* [rows][hch + dv] bf16: the head's q ‖ k ‖ v ‖ gate */
  uint32_t x;        /* [rows][d] bf16 */
  uint32_t gate_w;   /* [1 + nh][d] bf16: the head's rows of decay_beta */
  uint32_t seg;      /* [1 + nh][rows][kPrepWarps][32] f32: segments of the gates' dot products */
  uint32_t y;        /* [rows][dv] f32: the gated reads (over seg) */
  uint32_t vp;       /* [rows][nh·dv] f32: v' */
  uint32_t vec;      /* [rows][rech] f32: the record of a (head, row) */
  uint32_t rinv;     /* [rows][1 + nh] f32: what normalises q and the k_j */
  uint32_t fac;      /* [fac_n][factor_bytes]: records the start state needs */
  uint32_t bytes;
};

struct GdpStepP {
  const uint16_t* u;             /* entry e's rows start e · u_stride bytes on; likewise below */
  const uint16_t* x;
  uint16_t* out;
  float* rec;                    /* the gated reads, for the tests (where k_gdp_scan leaves them) */
  SpkStepCtl* ctl;
  const SpkSlotView* slot;
  const uint16_t* decay_beta;    /* [heads + heads·nh, d] */
  const uint16_t* conv;          /* [channels, 4] */
  const uint16_t* decay_params;  /* a_log[heads] ‖ dt_bias[heads] */
  const uint16_t* o_norm;        /* [heads·dv] */
  uint64_t u_stride, x_stride, out_stride, rec_stride, ctl_stride, slot_stride;
  uint64_t ring_offset, s_bytes;
  float qscale;
  uint32_t rows, heads, dk, dv, nh, d;
  uint32_t width, ch, qd, kd, od;
  uint32_t koff, voff, qoff, rech;
  uint32_t tpr, tpr_log2;
  uint32_t factor, factor_bytes;  /* factor commit; its record, rounded up for whole copies */
  uint32_t fac_n;                 /* records `fac` holds at a time: all of a chain, unless it lies over x */
  uint32_t reuse;                 /* seg and vec lie over gate_w and x: nothing is stored there before all is read */
  StepSmem at;
};

/* Copies `bytes` bytes, a multiple of 4, to shared memory at `off`; the threads share the work.
 * The caller commits and waits. */
__device__ __forceinline__ void stage(uint8_t* sm, uint32_t off, const void* src, uint32_t bytes) {
  const uint8_t* s = (const uint8_t*)src;
  if ((((uint32_t)(uintptr_t)src | off | bytes) & 15u) == 0u) {
    for (uint32_t o = threadIdx.x * 16u; o < bytes; o += blockDim.x * 16u) cp_async16(sm + off + o, s + o);
  } else {
    for (uint32_t o = threadIdx.x * 4u; o < bytes; o += blockDim.x * 4u) cp_async4(sm + off + o, s + o);
  }
}

/* TPR threads per state row (0: p.tpr) and R rows (0: p.rows), constants for the unroller. */
template <uint32_t TPR, uint32_t R>
__global__ void __launch_bounds__(kScanThreads) k_gdp_step(GdpStepP p) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr uint32_t kRows = R ? R : kMaxRows;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, warps = blockDim.x >> 5, hh = blockIdx.x, rows = R ? R : p.rows;
  const uint32_t tpr = TPR ? TPR : p.tpr, row = TPR ? tid / TPR : tid >> p.tpr_log2, part = tid & (tpr - 1u);
  /* Threads past the last state row run on row 0 and store nothing: every lane takes part in the
   * shuffles. */
  const bool live = row < p.dv;
  const uint32_t arow = live ? row : 0u;
  /* The head's conv channels in block order, q ‖ k ‖ v, and where each part starts among all. */
  const uint32_t roles = p.nh + 1u, kc = p.nh * p.dk, vc = p.nh * p.dv, hch = p.dk + kc + vc;
  const uint32_t q0 = hh * p.dk, k0 = p.qd + hh * kc, v0 = p.qd + p.kd + hh * vc;

  /* ---- before the wait: weights, the control block and what it leads to in the ring */
  SpkStepCtl* const ctl = row_at(p.ctl, p.ctl_stride, blockIdx.y);
  const SpkSlotView* const sv = row_at(p.slot, p.slot_stride, blockIdx.y);
  stage(sm, p.at.gate_w, p.decay_beta + (uint64_t)hh * p.d, p.d * 2u);
  stage(sm, p.at.gate_w + p.d * 2u, p.decay_beta + (uint64_t)(p.heads + hh * p.nh) * p.d, p.nh * p.d * 2u);
  stage(sm, p.at.conv, p.conv + (uint64_t)q0 * 4u, p.dk * 8u);
  stage(sm, p.at.conv + p.dk * 8u, p.conv + (uint64_t)k0 * 4u, kc * 8u);
  stage(sm, p.at.conv + (p.dk + kc) * 8u, p.conv + (uint64_t)v0 * 4u, vc * 8u);
  stage(sm, p.at.o_norm, p.o_norm + hh * p.dv, p.dv * 2u);
  const float a_log = bf16_to_f32(p.decay_params[hh]), dt_bias = bf16_to_f32(p.decay_params[p.heads + hh]);
  const Ring g = {(uint8_t*)sv->ring + p.ring_offset, sv->recurrent_bytes, sv->ring_entries};
  const uint32_t base = ctl->ring_base % g.entries;
  const uint64_t position = ctl->position;
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + part) * 4u, hoff = head_share(hh, p.dk, p.dv);
  uint32_t chain = 0;
  bool store = true;
  if (p.factor) {
    const uint32_t commit = ctl->commit_row;
    store = rows < g.entries && commit + 2u <= g.entries && commit <= kMaxChain;
    if (!store && hh == 0u && tid == 0u) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
    /* SpkStepCtl::factor_chain */
    while (store && chain < commit && ((position - chain) & 63u) != 0u) chain++;
  }
  float S[kEpt];
  load8(S, (const float*)(g.entry(base + g.entries - chain) + soff), tpr);
  const uint16_t* win = (const uint16_t*)(g.entry(base) + p.s_bytes);
  stage(sm, p.at.win, win + (uint64_t)q0 * 3u, p.dk * 6u);
  stage(sm, p.at.win + p.dk * 6u, win + (uint64_t)k0 * 3u, kc * 6u);
  stage(sm, p.at.win + (p.dk + kc) * 6u, win + (uint64_t)v0 * 3u, vc * 6u);
  auto record = [&](uint32_t t) { return g.entry(base + g.entries - chain + 1u + t) + hoff; };
  if (p.fac_n >= kMaxChain) {
    for (uint32_t t = 0; t < chain; t++) stage(sm, p.at.fac + t * p.factor_bytes, record(t), p.factor_bytes);
  } else {
    /* The records lie where x will: they are applied before it is asked for, as many at a time as
     * its rows make room for. */
    for (uint32_t t0 = 0; t0 < chain; t0 += p.fac_n) {
      const uint32_t n = min(chain - t0, p.fac_n);
      for (uint32_t t = 0; t < n; t++) stage(sm, p.at.fac + t * p.factor_bytes, record(t0 + t), p.factor_bytes);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      for (uint32_t t = 0; t < n; t++) replay(S, (const float*)(sm + p.at.fac + t * p.factor_bytes), arow, part, tpr, p.dk, p.dv, p.nh);
      __syncthreads();
    }
  }

  /* ---- u and x */
  spk_pdl_entry();
  const uint32_t urow = hch + p.dv;
  {
    stage(sm, p.at.x, row_at(p.x, p.x_stride, blockIdx.y), rows * p.d * 2u);
    const uint16_t* u = row_at(p.u, p.u_stride, blockIdx.y);
    for (uint32_t r = 0; r < rows; r++, u += p.width) {
      const uint32_t to = p.at.u + r * urow * 2u;
      stage(sm, to, u + q0, p.dk * 2u);
      stage(sm, to + p.dk * 2u, u + k0, kc * 2u);
      stage(sm, to + (p.dk + kc) * 2u, u + v0, vc * 2u);
      stage(sm, to + hch * 2u, u + p.ch + hh * p.dv, p.dv * 2u);
    }
  }
  cp_commit();
  cp_wait<0>();
  /* Every load from the ring precedes the first store to it: the destinations may be sources.
   * Other blocks own other heads' shares and channels, or other rings. */
  __syncthreads();
  if (p.fac_n >= kMaxChain)
    for (uint32_t t = 0; t < chain; t++) replay(S, (const float*)(sm + p.at.fac + t * p.factor_bytes), arow, part, tpr, p.dk, p.dv, p.nh);

  float* const vec = (float*)(sm + p.at.vec);
  float* const rinv = (float*)(sm + p.at.rinv);
  float* const seg = (float*)(sm + p.at.seg);
  float* const ys = (float*)(sm + p.at.y);
  float* const vps = (float*)(sm + p.at.vp);
  const uint16_t* const uu = (const uint16_t*)(sm + p.at.u);

  /* The gates' dot products over d: kPrepWarps segments each, a warp a segment, both columns of a
   * word in order. */
  {
    const uint32_t hw = p.d / 2u, iters = (hw + 31u) / 32u, per = (iters + kPrepWarps - 1u) / kPrepWarps;
    const uint32_t* const xw = (const uint32_t*)(sm + p.at.x);
    float acc[kRows];
    auto put = [&](uint32_t item) {
      const uint32_t w = item / kPrepWarps, s = item % kPrepWarps;
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++)
        if (r < rows) seg[((w * rows + r) * kPrepWarps + s) * 32u + lane] = acc[r];
    };
    for (uint32_t item = warp; item < roles * kPrepWarps; item += warps) {
      const uint32_t w = item / kPrepWarps, s = item % kPrepWarps;
      const uint32_t* const ww = (const uint32_t*)(sm + p.at.gate_w) + w * hw;
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++) acc[r] = 0.0f;
      for (uint32_t i = s * per * 32u + lane; i < min((s + 1u) * per * 32u, hw); i += 32u) {
        const uint32_t a = ww[i];
        const float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
#pragma unroll
        for (uint32_t r = 0; r < kRows; r++) {
          if (r < rows) {
            const uint32_t b = xw[r * hw + i];
            acc[r] = __fmaf_rn(a1, __uint_as_float(b & 0xFFFF0000u), __fmaf_rn(a0, __uint_as_float(b << 16), acc[r]));
          }
        }
      }
      if (!p.reuse) put(item);
    }
    /* From here on gate_w and x are free. */
    if (p.reuse) {
      __syncthreads();
      if (warp < roles * kPrepWarps) put(warp);
    }
  }
  /* Per channel: the causal conv (kernel 4) and SiLU of every row, into its place in the record,
   * and the window after the row, its three most recent raw inputs, oldest first. */
  for (uint32_t c = tid; c < hch; c += blockDim.x) {
    const uint64_t cw = ((const uint64_t*)(sm + p.at.conv))[c];
    const uint16_t* const tap = (const uint16_t*)(sm + p.at.win) + c * 3u;
    const uint32_t kv = c - p.dk;
    const uint32_t to = c < p.dk ? p.qoff + c : kv < kc ? p.koff + kv : p.voff + (kv - kc);
    const uint32_t i = c < p.dk ? q0 + c : kv < kc ? k0 + kv : v0 + (kv - kc);
    float t0 = bf16_to_f32(tap[0]), t1 = bf16_to_f32(tap[1]), t2 = bf16_to_f32(tap[2]);
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      if (r < rows) {
        const float t3 = bf16_to_f32(uu[r * urow + c]);
        vec[r * p.rech + to] = siluf(conv4(t0, t1, t2, t3, cw));
        if (store) {
          uint16_t* w = (uint16_t*)(g.entry(base + 1u + r) + p.s_bytes) + (uint64_t)i * 3u;
          w[0] = (uint16_t)(__float_as_uint(t1) >> 16);
          w[1] = (uint16_t)(__float_as_uint(t2) >> 16);
          w[2] = (uint16_t)(__float_as_uint(t3) >> 16);
        }
        t0 = t1;
        t1 = t2;
        t2 = t3;
      }
    }
  }
  __syncthreads();

  /* A warp per (row, role): the gate from its segments, and the vector's L2 norm. */
  for (uint32_t item = warp; item < roles * rows; item += warps) {
    const uint32_t w = item % roles, r = item / roles;
    const float* sg = seg + (w * rows + r) * kPrepWarps * 32u + lane;
    float tot = sg[0];
#pragma unroll
    for (uint32_t s = 1; s < kPrepWarps; s++) tot = __fadd_rn(tot, sg[s * 32u]);
    tot = warp_sum(tot);
    const float gate = w == 0u ? decay_gate(tot, a_log, dt_bias) : sigmoidf(tot);
    const float* v = vec + r * p.rech + (w == 0u ? p.qoff : p.koff + (w - 1u) * p.dk);
    float ss = 0.0f;
    for (uint32_t e = lane; e < p.dk; e += 32u) ss = __fmaf_rn(v[e], v[e], ss);
    ss = warp_sum(ss);
    if (lane == 0u) {
      vec[r * p.rech + w] = gate;
      rinv[r * roles + w] = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));
    }
  }
  __syncthreads();
  /* q̂ and the k̂_j, in place. */
  for (uint32_t c = tid; c < p.dk + kc; c += blockDim.x) {
    const uint32_t to = c < p.dk ? p.qoff + c : p.koff + (c - p.dk), w = c / p.dk;
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      if (r < rows) {
        const float v = __fmul_rn(vec[r * p.rech + to], rinv[r * roles + w]);
        vec[r * p.rech + to] = w == 0u ? __fmul_rn(v, p.qscale) : v;
      }
    }
  }
  __syncthreads();

  /* The recurrence, row by row. */
  auto stores_full = [&](uint32_t r) { return !p.factor || r == 0u || ((position + r + 1u) & 63u) == 0u; }; /* SpkStepCtl::stores_full */
  for (uint32_t r = 0; r < rows; r++) {
    const float* const rec = vec + r * p.rech;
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
      if (live && part == 0u) vps[r * vc + j * p.dv + arow] = vp;
    }
    /* The read uses the state after all updates; the output gate comes before the norm. */
    float q[kEpt];
    load8(q, rec + p.qoff + part, tpr);
    const float o = group_sum(dot_part(S, q), tpr);
    if (live && part == 0u) ys[r * p.dv + arow] = __fmul_rn(o, siluf(bf16_to_f32(uu[r * urow + hch + arow])));
    if (store && live && stores_full(r)) store8((float*)(g.entry(base + 1u + r) + soff), tpr, S);
  }
  __syncthreads();

  /* The factor records, k̂ ‖ v' ‖ e, of the rows whose state was not stored. */
  if (p.factor && store) {
    for (uint32_t r = 1; r < rows; r++) {
      if (stores_full(r)) continue;
      float* const f = (float*)(g.entry(base + 1u + r) + hoff);
      const float* const rec = vec + r * p.rech;
      for (uint32_t i = tid; i <= kc + vc; i += blockDim.x) f[i] = i < kc ? rec[p.koff + i] : i < kc + vc ? vps[r * vc + (i - kc)] : rec[0];
    }
  }
  /* The gated per-head RMSNorm (eps 1e-5), a warp per row. */
  const uint16_t* on = (const uint16_t*)(sm + p.at.o_norm);
  uint16_t* const out = row_at(p.out, p.out_stride, blockIdx.y);
  float* const reads = row_at(p.rec, p.rec_stride, blockIdx.y);
  for (uint32_t t = warp; t < rows; t += warps) {
    const float* y = ys + t * p.dv;
    float ss = 0.0f;
    for (uint32_t a = lane; a < p.dv; a += 32u) ss = __fmaf_rn(y[a], y[a], ss);
    ss = warp_sum(ss);
    const float rn = 1.0f / sqrtf(__fadd_rn(ss / (float)p.dv, 1e-5f));
    uint16_t* o = out + (uint64_t)t * p.od + hh * p.dv;
    float* rr = reads + ((uint64_t)hh * rows + t) * p.rech + p.voff;
    for (uint32_t a = lane; a < p.dv; a += 32u) {
      o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rn), bf16_to_f32(on[a])));
      rr[a] = y[a];
    }
  }
}

template <uint32_t TPR, uint32_t R>
SpkStatus launch_step(SpkRt* rt, const GdpStepP& p, uint32_t entries, uint32_t threads) {
  static bool allowed = false;
  if (!allowed) {
    SPK_CUDA(rt, cudaFuncSetAttribute(k_gdp_step<TPR, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemLimit));
    allowed = true;
  }
  const dim3 grid(p.heads, entries);
  /* Behind an in-projection that left SMs to the side (SpkRt::room) not a dependent launch: placed early, these
   * blocks, which fill an SM, took them, and the router waited for the in-projection after all. */
  if (rt->room == 2 && !rt->lane) {
    rt->room = 0;
    spk_launch_alone(rt, k_gdp_step<TPR, R>, grid, threads, p.at.bytes, p);
  } else {
    spk_launch(rt, k_gdp_step<TPR, R>, grid, threads, p.at.bytes, p);
  }
  return spk_launched(rt, "K09 gdp step");
}

}  // namespace

extern "C" SpkStatus spk_k_gdp_decode(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  SPK_ARGS(rt, a, "K09");
  GdpStepP p = {};
  p.rows = a->entry_rows ? a->entry_rows : a->rows;
  SPK_REQUIRE(rt, p.rows > 0 && a->heads > 0 && a->key_dim > 0 && a->value_dim > 0 && a->householder > 0 && a->d_model > 0, "K09: empty geometry");
  SPK_REQUIRE(rt, a->rows % p.rows == 0, "K09: %u rows are not whole entries of %u", a->rows, p.rows);
  SPK_REQUIRE(rt, a->u && a->x && a->out && a->decay_beta && a->conv && a->decay_params && a->o_norm_weight && a->ctl && a->slot, "K09: null buffer");
  SPK_REQUIRE(rt, a->records, "K09: the CUDA mixer needs the records scratch (heads × rows × record floats)");
  const uint32_t entries = a->rows / p.rows;
  p.u = (const uint16_t*)a->u;
  p.x = (const uint16_t*)a->x;
  p.out = (uint16_t*)a->out;
  p.rec = (float*)a->records;
  p.ctl = (SpkStepCtl*)a->ctl;
  p.slot = a->slot;
  p.decay_beta = (const uint16_t*)a->decay_beta;
  p.conv = (const uint16_t*)a->conv;
  p.decay_params = (const uint16_t*)a->decay_params;
  p.o_norm = (const uint16_t*)a->o_norm_weight;
  p.ring_offset = a->ring_offset;
  p.heads = a->heads;
  p.dk = a->key_dim;
  p.dv = a->value_dim;
  p.nh = a->householder;
  p.d = a->d_model;
  p.factor = a->flags & SPK_GDP_FACTOR_COMMIT;
  /* A block: dk / kEpt threads (a power of two, inside a warp) per state row. */
  p.tpr = p.dk / kEpt;
  const uint32_t threads = (uint32_t)spk_up((uint64_t)p.dv * p.tpr, 32);
  const uintptr_t words = (uintptr_t)p.u | (uintptr_t)p.x | (uintptr_t)p.decay_beta | (uintptr_t)p.o_norm | (uintptr_t)p.rec;
  if (p.dk % kEpt != 0 || (p.tpr & (p.tpr - 1u)) != 0 || p.tpr > 32u || threads > kScanThreads || p.dv % 2u != 0 || p.d % 2u != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K09: key dimension %u, value dimension %u or d_model %u is outside what the kernel handles", p.dk, p.dv, p.d);
  if ((words & 3u) != 0 || ((uintptr_t)p.conv & 7u) != 0 || p.ring_offset % 4u != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K09: a buffer or the ring offset is not aligned for word loads");
  if (p.rows > kMaxRows) return spk_fail(rt, SPK_E_UNSUPPORTED, "K09: %u rows per entry; a window has at most %u", p.rows, kMaxRows);
  if (p.factor && factor_floats(p.nh, p.dk, p.dv) > (uint64_t)p.dv * p.dk)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K09: a factor record (%llu floats) does not fit a head's state (%u floats)",
                    (unsigned long long)factor_floats(p.nh, p.dk, p.dv), p.dv * p.dk);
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
  p.u_stride = (uint64_t)p.rows * p.width * 2u;
  p.x_stride = (uint64_t)p.rows * p.d * 2u;
  p.out_stride = (uint64_t)p.rows * p.od * 2u;
  p.rec_stride = (uint64_t)p.rows * p.heads * p.rech * 4u;
  p.ctl_stride = sizeof(SpkStepCtl);
  p.slot_stride = sizeof(SpkSlotView);
  /* Whole 16-byte copies where the head's share holds the few bytes past the record. */
  p.factor_bytes = (uint32_t)factor_floats(p.nh, p.dk, p.dv) * 4u;
  if (((p.factor_bytes + 15u) & ~15u) <= p.dv * p.dk * 4u) p.factor_bytes = (p.factor_bytes + 15u) & ~15u;
  const uint32_t roles = p.nh + 1u, hch = p.dk + p.nh * (p.dk + p.dv);
  auto lay_out = [&](bool reuse, uint32_t fac_n) {
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
      const uint64_t off = at;
      at = spk_up(at + bytes, 16);
      return (uint32_t)off;
    };
    p.at.win = take((uint64_t)hch * 6u);
    p.at.conv = take((uint64_t)hch * 8u);
    p.at.o_norm = take((uint64_t)p.dv * 2u);
    p.at.u = take((uint64_t)p.rows * (hch + p.dv) * 2u);
    const uint64_t first = at;
    p.at.x = take((uint64_t)p.rows * p.d * 2u);
    p.at.gate_w = take((uint64_t)roles * p.d * 2u);
    const uint64_t last = at;
    if (reuse) at = first;
    p.at.seg = take((uint64_t)roles * p.rows * kPrepWarps * 32u * 4u);
    p.at.vec = take((uint64_t)p.rows * p.rech * 4u);
    p.at.rinv = take((uint64_t)p.rows * roles * 4u);
    if (at < last) at = last;
    /* The recurrence's results take the place of the segments, which nothing reads by then: per
     * row and role dv floats, against the kPrepWarps · 32 of a gate's segments. */
    p.at.y = p.at.seg;
    p.at.vp = p.at.y + p.rows * p.dv * 4u;
    p.at.fac = fac_n < kMaxChain ? p.at.x : take(p.factor ? (uint64_t)kMaxChain * p.factor_bytes : 0u);
    p.reuse = reuse;
    p.fac_n = fac_n;
    return at;
  };
  uint64_t bytes = lay_out(false, kMaxChain);
  /* With a warp for every segment, all of them are in registers when the first is stored. */
  if (bytes > kSmemLimit && threads / 32u >= roles * kPrepWarps) {
    bytes = lay_out(true, kMaxChain);
    const uint32_t over_x = p.rows * p.d * 2u / p.factor_bytes;
    if (bytes > kSmemLimit && p.factor && over_x > 0u) bytes = lay_out(true, over_x < kMaxChain ? over_x : kMaxChain - 1u);
  }
  if (p.dv > kPrepWarps * 32u || bytes > kSmemLimit)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K09: a head's inputs for %u rows (%llu bytes) do not fit the shared memory of a block", p.rows, (unsigned long long)bytes);
  p.at.bytes = (uint32_t)bytes;
  if (p.tpr == 16u) {
    switch (p.rows) {
      case 1: return launch_step<16, 1>(rt, p, entries, threads);
      case 2: return launch_step<16, 2>(rt, p, entries, threads);
      case 3: return launch_step<16, 3>(rt, p, entries, threads);
    }
  }
  return launch_step<0, 0>(rt, p, entries, threads);
}

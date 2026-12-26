/* K05 router_topk — router scores, top-k, adaptive pruning, weights and route grouping
 * (CUDA_KERNELS.md K05; semantics: sparkplug-core/src/reference/k05.rs).
 *
 *   router_gate    decode: one warp per expert row, FP32 FMA over 16-byte loads, up to 8 rows. For up
 *                  to three rows a lane has its whole share of the row in flight at once, for more
 *                  half of it: the kernel runs beside the mixer's first matrix, whose requests fill
 *                  the memory system's queues, and there every load that waits for another costs
 *                  microseconds.
 *                  A step program over several slots (`entry_rows`) with more rows takes
 *                  router_gate_rows, one pass over the gate with the operations of router_gate in
 *                  its order: every row has the logits it has alone. Prefill and the MTP draft
 *                  router pass no control block and take the BF16 tensor-core path instead:
 *                  k_linear_gate_bf16 for one aligned [512, 3072] row, or K04's GEMM, so a row's
 *                  logits do not depend on how many rows are read with it.
 *   router_select  one warp per row. Each lane owns the experts ≡ lane (mod 32); a pass picks the
 *                  best remaining key (ties to the lower id), so slot s is the s-th best. Pruning,
 *                  renormalisation and the kept count are warp-synchronous: lane s is route s and
 *                  every sum runs in the reference's order (slot order, or rank order for the
 *                  cumulative mass).
 *   grouping       ≤ 8 rows: fused into the select block, one thread per route, positions by
 *                  counting. More rows: the select pass counts routes per expert with atomics into
 *                  the unused tail of the record, then router_fill (one warp per expert) scans the
 *                  ids 32 tokens at a time and appends in token order.
 *
 * `active_routes` counts per slot: a row's kept routes go to the control block of its entry.
 *
 * The CUDA router needs a `logits` buffer (rows × experts f32) unless `logits_in` is given.
 */
#include "common.cuh"

#ifndef SPK_L2HINT_K05
#define SPK_L2HINT_K05 (SPK_L2_HINTS ? 2 : 0) /* spk_ld_weight: the decode kernels' 16-byte words of the gate (common.cuh) */
#endif

namespace {

constexpr uint32_t kMaxExperts = 1024; /* a lane's experts fit a 32-bit mask */
constexpr uint32_t kMaxTopK = 32;      /* one lane per route */

struct RouterP {
  const uint16_t* gate; /* BF16 [E, d] */
  const uint16_t* x;    /* BF16 [rows, d] */
  const float* bias;    /* f32 [E] */
  const float* src;     /* the logits the selection reads, f32 [rows, E] */
  float* logits;        /* gate output; for select, a copy target or NULL */
  int32_t* ids;         /* [rows, k] */
  float* weights;       /* [rows, k] */
  SpkGroupsView g;      /* Groups record (g.size == NULL: none), resolved by the launcher */
  SpkStepCtl* ctl;
  float routed_scale, cum_mass;
  uint32_t e, d, top_k, min_k, prune;
  uint32_t rows;        /* rows of the window (the Groups layout is sized by it) */
  uint32_t entry_rows;  /* rows per entry of a batched call; 0: all rows count in *ctl */
  uint32_t row_sel;
  uint32_t wide;        /* gate: rows are 16-byte aligned */
  uint32_t clear;       /* gate of a batch: it also zeroes the counters g.tail, which the selection adds to */
};

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

/* Eight products of a gate row, in column order. */
__device__ __forceinline__ float gate_dot8(float s, const uint4& w, const uint4& x) {
  s = __fmaf_rn(bf16_lo(w.x), bf16_lo(x.x), s);
  s = __fmaf_rn(bf16_hi(w.x), bf16_hi(x.x), s);
  s = __fmaf_rn(bf16_lo(w.y), bf16_lo(x.y), s);
  s = __fmaf_rn(bf16_hi(w.y), bf16_hi(x.y), s);
  s = __fmaf_rn(bf16_lo(w.z), bf16_lo(x.z), s);
  s = __fmaf_rn(bf16_hi(w.z), bf16_hi(x.z), s);
  s = __fmaf_rn(bf16_lo(w.w), bf16_lo(x.w), s);
  s = __fmaf_rn(bf16_hi(w.w), bf16_hi(x.w), s);
  return s;
}

/* A block is four warps, so that one fits an SM beside a block of `k_linear_u4_rows` (72 registers a
 * thread, 24 warps). WORDS: 16-byte words of a gate row a lane has in flight; 12 are all of its share
 * at d = 3072. They are requested before the wait for the activations, which arrive as whole lines,
 * all of a block's at once, in the SM's L1, where every warp then finds them. The launcher sets `wide`
 * where the gate's rows and x's are whole 16-byte words at multiples of 16, as the model's are; any
 * other gate is read by the BF16 value, without an L2 hint. */
constexpr uint32_t kGateBlockWarps = 4;
template <uint32_t R, uint32_t WORDS>
__global__ void __launch_bounds__(kGateBlockWarps * 32) k_router_gate(RouterP p, uint32_t m_rows) {
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t e = blockIdx.x * kGateBlockWarps + warp, words = p.d / 8u;
  const uint16_t* wr = p.gate + (uint64_t)e * p.d;
  const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K05>();
  uint4 wv[WORDS];
  auto request = [&](uint32_t i0, bool early) {
#pragma unroll
    for (uint32_t j = 0; j < WORDS; j++) {
      const uint4* at = (const uint4*)wr + i0 + 32u * j;
      if (!p.wide || e >= p.e || i0 + 32u * j >= words) {
        wv[j] = make_uint4(0u, 0u, 0u, 0u);
      } else {
        wv[j] = early ? spk_ld_weight_early<SPK_L2HINT_K05>(at, l2_policy) : spk_ld_weight<SPK_L2HINT_K05>(at, l2_policy);
      }
    }
  };
  request(lane, true);
  spk_pdl_entry();
  const uint32_t row0 = p.row_sel == SPK_ROWS_COMMIT ? p.ctl->commit_row : 0u;
  const uint16_t* x = p.x + (uint64_t)row0 * p.d;
  float acc[R];
#pragma unroll
  for (uint32_t m = 0; m < R; m++) acc[m] = 0.0f;
  if (p.wide) {
    for (uint32_t l = tid; l < m_rows * ((words + 7u) / 8u); l += kGateBlockWarps * 32u) {
      uint32_t v;
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(x + (uint64_t)l * 64u));
    }
    if (e >= p.e) return;
    for (uint32_t i0 = lane; i0 < words; i0 += 32u * WORDS) {
      if (i0 != lane) request(i0, false);
#pragma unroll
      for (uint32_t j = 0; j < WORDS; j++) {
        const uint32_t i = i0 + 32u * j;
        if (i >= words) break;
#pragma unroll
        for (uint32_t m = 0; m < R; m++)
          if (m < m_rows) acc[m] = gate_dot8(acc[m], wv[j], ((const uint4*)(x + (uint64_t)m * p.d))[i]);
      }
    }
  } else {
    if (e >= p.e) return;
    for (uint32_t i = lane; i < p.d; i += 32u) {
      const float w = bf16_to_f32(__ldg(wr + i));
#pragma unroll
      for (uint32_t m = 0; m < R; m++)
        if (m < m_rows) acc[m] += w * bf16_to_f32(x[(uint64_t)m * p.d + i]);
    }
  }
#pragma unroll
  for (uint32_t m = 0; m < R; m++) {
    if (m >= m_rows) break;
    float v = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) p.logits[(uint64_t)(row0 + m) * p.e + e] = v;
  }
}

/* router_gate for a batch: a block takes kGateRows rows and 2 · kGateWarps experts, a warp two
 * experts; the block's rows are staged in shared memory, so the grid reads the gate from memory
 * once and a weight serves kGateRows products per load. A lane adds the products router_gate's lane
 * adds, in the same order. Shared: x[kGateRows][d] BF16.
 *
 * The blocks of the other rows read the same gate rows again, from L2. So these loads ask for 256-byte
 * blocks as router_gate's do, but not to be evicted first. */
constexpr uint32_t kGateRows = 8, kGateWarps = 16, kGateAhead = 4;
constexpr int kGateRowsHint = SPK_L2HINT_K05 == 2 ? 1 : SPK_L2HINT_K05;
__global__ void __launch_bounds__(kGateWarps * 32) k_router_gate_rows(RouterP p) {
  extern __shared__ uint8_t sm[];
  constexpr uint32_t T = kGateWarps * 32u;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t e0 = (blockIdx.x * kGateWarps + warp) * 2u, r0 = blockIdx.y * kGateRows;
  const uint32_t ne = e0 >= p.e ? 0u : (p.e - e0 < 2u ? 1u : 2u);
  if (blockIdx.y == 0u) spk_prefetch_l2(p.gate + (uint64_t)e0 * p.d, (uint64_t)ne * p.d * 2u, lane, 32u);
  spk_pdl_entry();
  if (p.clear && blockIdx.y == 0u && lane < ne) p.g.tail[e0 + lane] = 0u;
  const uint32_t nr = p.rows - r0 < kGateRows ? p.rows - r0 : kGateRows, words = p.d / 8u;
  const uint4* xg = (const uint4*)(p.x + (uint64_t)r0 * p.d);
  for (uint32_t i = tid; i < nr * words; i += T) cp_async16(sm + i * 16u, xg + i);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  if (ne == 0u) return;
  const uint4* w = (const uint4*)(p.gate + (uint64_t)e0 * p.d);
  float acc[2][kGateRows];
#pragma unroll
  for (uint32_t k = 0; k < 2u; k++)
#pragma unroll
    for (uint32_t m = 0; m < kGateRows; m++) acc[k][m] = 0.0f;
  for (uint32_t i0 = lane; i0 < words; i0 += 32u * kGateAhead) {
    uint4 wv[2][kGateAhead];
#pragma unroll
    for (uint32_t k = 0; k < 2u; k++)
#pragma unroll
      for (uint32_t j = 0; j < kGateAhead; j++)
        wv[k][j] = k < ne && i0 + 32u * j < words ? spk_ld_weight<kGateRowsHint>(w + (uint64_t)k * words + i0 + 32u * j) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (uint32_t j = 0; j < kGateAhead; j++) {
      const uint32_t i = i0 + 32u * j;
      if (i >= words) continue;
#pragma unroll
      for (uint32_t m = 0; m < kGateRows; m++) {
        if (m >= nr) continue;
        const uint4 xv = ((const uint4*)sm)[m * words + i];
#pragma unroll
        for (uint32_t k = 0; k < 2u; k++) acc[k][m] = gate_dot8(acc[k][m], wv[k][j], xv);
      }
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < 2u; k++) {
#pragma unroll
    for (uint32_t m = 0; m < kGateRows; m++) {
      if (k >= ne || m >= nr) continue;
      float v = acc[k][m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
      if (lane == 0u) p.logits[(uint64_t)(r0 + m) * p.e + e0 + k] = v;
    }
  }
}

__device__ __forceinline__ bool key_better(float bv, uint32_t bid, float av, uint32_t aid) { return bv > av || (bv == av && bid < aid); }

/* Shared memory, 4-byte words: key[8][E] | rid[256] | rw[256] | first[256] | acc[8]. */
__global__ void __launch_bounds__(256) k_router_select(RouterP p, uint32_t sel_rows, uint32_t fused) {
  spk_pdl_entry();
  extern __shared__ uint32_t smem[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t E = p.e, K = p.top_k;
  float* key = (float*)smem + (uint64_t)warp * E;
  int32_t* rid = (int32_t*)smem + 8u * E;
  float* rw = (float*)(rid + 256);
  uint32_t* first_s = (uint32_t*)(rw + 256);
  uint32_t* acc_s = first_s + 256;

  const uint32_t local = blockIdx.x * 8u + warp; /* index among the selected rows */
  const bool live = local < sel_rows;
  const uint32_t row = p.row_sel == SPK_ROWS_COMMIT ? p.ctl->commit_row : local;
  const bool has = lane < K;
  int32_t my_id = -1;
  float my_w = 0.0f;
  bool keep = false;
  uint32_t kept_n = 0;

  /* The keys of `n` rows of logits, the threads of the block together, eight loads of a thread in
   * flight: 16 dependent ones a lane were most of a window's select beside a streaming matrix. */
  auto keys = [&](const float* lg, uint32_t n, uint32_t row_first) {
    for (uint32_t i0 = tid; i0 < n * E; i0 += 4u * 256u) {
      float l[4], b[4];
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) {
        const uint32_t i = i0 + j * 256u;
        l[j] = i < n * E ? lg[i] : 0.0f;
        b[j] = i < n * E ? __ldg(p.bias + i % E) : 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) {
        const uint32_t i = i0 + j * 256u;
        if (i >= n * E) break;
        if (p.logits) p.logits[(uint64_t)row_first * E + i] = l[j];
        const float v = sigmoidf(l[j]) + b[j];
        ((float*)smem)[i] = isnan(v) ? -INFINITY : v;
      }
    }
  };

  /* One selecting row (decode): the block ranks the row's keys together. An expert's rank is the
   * number of keys better than its own in key_better's total order, so slot s receives the expert
   * of rank s — what the warp's s-th argmax pass below picks. Ten dependent passes of one warp
   * were most of this kernel's time. */
  const bool coop = sel_rows == 1u && E >= K && K <= 32u;
  if (coop) {
    const uint32_t row1 = p.row_sel == SPK_ROWS_COMMIT ? p.ctl->commit_row : 0u;
    const float* lg = p.src + (uint64_t)row1 * E;
    float* key0 = (float*)smem;
    keys(lg, 1u, row1);
    __syncthreads();
    for (uint32_t e = tid; e < E; e += 256u) {
      const float v = key0[e];
      uint32_t rank = 0;
      for (uint32_t j = 0; j < E; j++) rank += key_better(key0[j], j, v, e) ? 1u : 0u;
      if (rank < K) first_s[rank] = e;
    }
    __syncthreads();
  } else {
    const uint32_t r0 = blockIdx.x * 8u;
    keys(p.src + (uint64_t)r0 * E, sel_rows - r0 < 8u ? sel_rows - r0 : 8u, r0);
    __syncthreads();
  }

  if (live) {
    const float* lg = p.src + (uint64_t)row * E;
    if (coop) {
      if (lane < K) my_id = (int32_t)first_s[lane];
    } else {
    uint32_t picked = 0; /* bit j: expert lane + 32·j is taken */
    for (uint32_t s = 0; s < K; s++) {
      float bv = -INFINITY;
      uint32_t bid = 0xFFFFFFFFu;
      for (uint32_t e = lane, j = 0; e < E; e += 32u, j++) {
        const float v = key[e];
        if (!((picked >> j) & 1u) && key_better(v, e, bv, bid)) {
          bv = v;
          bid = e;
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, o);
        if (key_better(ov, oid, bv, bid)) {
          bv = ov;
          bid = oid;
        }
      }
      if ((bid & 31u) == lane) picked |= 1u << (bid >> 5);
      if (lane == s) my_id = (int32_t)bid;
    }
    }
    if (has) my_w = sigmoidf(lg[my_id]);
    keep = has;
    if (p.prune) {
      /* Rank by weight (descending, ties to the lower expert id); a route survives while the
       * normalised mass of the better-ranked ones is below cum_mass, or within min_k. */
      uint32_t rank = 0;
      float total = 0.0f;
      for (uint32_t j = 0; j < K; j++) {
        const float wj = __shfl_sync(0xFFFFFFFFu, my_w, j);
        const int32_t idj = __shfl_sync(0xFFFFFFFFu, my_id, j);
        total += wj;
        if (has && (wj > my_w || (wj == my_w && idj < my_id))) rank++;
      }
      uint32_t inv = 0; /* the slot whose rank is this lane */
      for (uint32_t j = 0; j < K; j++) {
        const uint32_t rj = __shfl_sync(0xFFFFFFFFu, rank, j);
        if (rj == lane) inv = j;
      }
      const float w_ranked = __shfl_sync(0xFFFFFFFFu, my_w, inv);
      float before = 0.0f;
      for (uint32_t r = 0; r < K; r++) {
        const float wr = __shfl_sync(0xFFFFFFFFu, w_ranked, r);
        if (r < rank) before += wr;
      }
      keep = has && (rank < p.min_k || before / total < p.cum_mass);
    }
    float kept_sum = 0.0f;
    for (uint32_t j = 0; j < K; j++) {
      const float wj = __shfl_sync(0xFFFFFFFFu, my_w, j);
      const uint32_t kj = __shfl_sync(0xFFFFFFFFu, (uint32_t)keep, j);
      if (kj) {
        kept_sum += wj;
        kept_n++;
      }
    }
    if (has) {
      my_w = keep ? my_w / kept_sum * p.routed_scale : 0.0f;
      if (!keep) my_id = -1;
      p.ids[(uint64_t)row * K + lane] = my_id;
      p.weights[(uint64_t)row * K + lane] = my_w;
    }
  }
  /* A route enters the grouping if it is kept, in range and its weight is not zero. */
  const bool valid = live && has && keep && my_w != 0.0f && (uint32_t)my_id < E;
  if (fused) {
    rid[tid] = valid ? my_id : -1;
    rw[tid] = my_w;
  } else if (valid && p.g.size) {
    atomicAdd(p.g.tail + my_id, 1u);
  }
  if (lane == 0) acc_s[warp] = kept_n;
  __syncthreads();
  if (p.ctl && p.entry_rows) {
    if (lane == 0 && live) atomicAdd(&((SpkStepCtl*)((uint8_t*)p.ctl + (uint64_t)(local / p.entry_rows) * sizeof(SpkStepCtl)))->active_routes, kept_n);
  } else if (tid == 0 && p.ctl) {
    uint32_t n = 0;
    for (uint32_t w = 0; w < 8u; w++) n += acc_s[w];
    atomicAdd(&p.ctl->active_routes, n);
  }
  if (!fused) return;

  /* Fused grouping: thread = route (row of its warp, slot = lane). Distinct experts in increasing
   * id, their routes in (token, slot) order: every position is a count over the block's routes. */
  const int32_t id = rid[tid];
  uint32_t pos = 0, same_before = 0, cnt = 0;
  if (id >= 0) {
    for (uint32_t w = 0; w < sel_rows; w++) {
      for (uint32_t s = 0; s < K; s++) {
        const uint32_t j = w * 32u + s;
        const int32_t idj = rid[j];
        if (idj < 0) continue;
        if (idj < id || (idj == id && j < tid)) pos++;
        if (idj == id) {
          cnt++;
          if (j < tid) same_before++;
        }
      }
    }
  }
  const bool first = id >= 0 && same_before == 0;
  first_s[tid] = first ? 1u : 0u;
  __syncthreads();
  if (first) {
    uint32_t gidx = 0;
    for (uint32_t w = 0; w < sel_rows; w++) {
      for (uint32_t s = 0; s < K; s++) {
        const uint32_t j = w * 32u + s;
        if (first_s[j] && rid[j] < id) gidx++;
      }
    }
    p.g.expert[gidx] = id;
    p.g.count[gidx] = (int32_t)cnt;
  }
  if (id >= 0) {
    p.g.token[pos] = (int32_t)row;
    p.g.slot[pos] = (int32_t)lane;
    p.g.weight[pos] = rw[tid];
  }
  const uint32_t nfirst = (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, first));
  __syncthreads(); /* acc_s was read above */
  if (lane == 0) acc_s[warp] = nfirst;
  __syncthreads();
  if (tid == 0) {
    uint32_t n = 0;
    for (uint32_t w = 0; w < 8u; w++) n += acc_s[w];
    p.g.size[0] = (int32_t)n;
  }
}

/* Grouping for more than 8 rows: one warp per expert, 32 tokens per step. Shared: count[E]. */
__global__ void __launch_bounds__(256) k_router_fill(RouterP p) {
  spk_pdl_entry();
  extern __shared__ uint32_t cnt_s[];
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t E = p.e, K = p.top_k;
  const uint32_t* tmp = p.g.tail;
  for (uint32_t i = tid; i < E; i += 256u) cnt_s[i] = tmp[i];
  __syncthreads();
  const uint32_t e = blockIdx.x * 8u + warp;
  uint32_t base = 0, gidx = 0, size = 0;
  for (uint32_t i = lane; i < E; i += 32u) {
    const uint32_t c = cnt_s[i];
    if (i < e) {
      base += c;
      gidx += c != 0u;
    }
    size += c != 0u;
  }
  for (int o = 16; o > 0; o >>= 1) {
    base += __shfl_xor_sync(0xFFFFFFFFu, base, o);
    gidx += __shfl_xor_sync(0xFFFFFFFFu, gidx, o);
    size += __shfl_xor_sync(0xFFFFFFFFu, size, o);
  }
  if (blockIdx.x == 0 && tid == 0) p.g.size[0] = (int32_t)size;
  if (e >= E) return;
  const uint32_t mine = cnt_s[e];
  if (mine == 0u) return;
  if (lane == 0) {
    p.g.expert[gidx] = (int32_t)e;
    p.g.count[gidx] = (int32_t)mine;
  }
  int32_t* token = p.g.token;
  int32_t* slot = p.g.slot;
  float* weight = p.g.weight;
  uint32_t run = base;
  for (uint32_t t0 = 0; t0 < p.rows; t0 += 32u) {
    const uint32_t t = t0 + lane;
    int32_t s_hit = -1;
    float w_hit = 0.0f;
    if (t < p.rows) {
      const int32_t* idr = p.ids + (uint64_t)t * K;
      for (uint32_t s = 0; s < K; s++) {
        if (idr[s] == (int32_t)e) {
          const float w = p.weights[(uint64_t)t * K + s];
          if (w != 0.0f) {
            s_hit = (int32_t)s;
            w_hit = w;
          }
        }
      }
    }
    const uint32_t hits = __ballot_sync(0xFFFFFFFFu, s_hit >= 0);
    if (s_hit >= 0) {
      const uint32_t at = run + (uint32_t)__popc(hits & ((1u << lane) - 1u));
      token[at] = (int32_t)t;
      slot[at] = s_hit;
      weight[at] = w_hit;
    }
    run += (uint32_t)__popc(hits);
  }
}

}  // namespace

extern "C" SpkStatus spk_k_router_topk(SpkRt* rt, const SpkRouterArgs* a) {
  SPK_ARGS(rt, a, "K05");
  const uint32_t E = a->gate.n, K = a->top_k;
  SPK_REQUIRE(rt, K >= 1 && K <= E, "K05: router top_k must be in 1..=n_experts");
  if (E > kMaxExperts || K > kMaxTopK) return spk_fail(rt, SPK_E_UNSUPPORTED, "K05: %u experts, top-%u exceed the kernel's %u / %u", E, K, kMaxExperts, kMaxTopK);
  SPK_REQUIRE(rt, a->bias && a->ids && a->weights && a->rows > 0, "K05: null bias, ids or weights, or no rows");
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, !commit || a->ctl, "K05: ROWS_COMMIT needs the step control block");
  const uint32_t sel = commit ? 1u : a->rows;
  SPK_REQUIRE(rt, a->entry_rows == 0 || (!commit && a->rows % a->entry_rows == 0), "K05: %u rows are not whole entries of %u", a->rows, a->entry_rows);

  RouterP p;
  p.gate = (const uint16_t*)a->gate.dev;
  p.x = (const uint16_t*)a->x;
  p.bias = (const float*)a->bias;
  p.src = (const float*)a->logits_in;
  p.logits = (float*)a->logits;
  p.ids = (int32_t*)a->ids;
  p.weights = (float*)a->weights;
  p.g = spk_groups_view(a->groups, E, a->rows, K);
  p.ctl = a->ctl;
  p.routed_scale = a->routed_scale;
  p.cum_mass = a->cum_mass;
  p.e = E;
  p.d = a->gate.k;
  p.top_k = K;
  p.min_k = a->min_k;
  p.prune = a->prune;
  p.rows = a->rows;
  p.entry_rows = a->entry_rows;
  p.row_sel = a->row_sel;
  p.wide = 0;
  p.clear = 0;

  if (!a->logits_in) {
    SPK_REQUIRE(rt, a->gate.format == SPK_FMT_RAW_BF16 && a->gate.dev && a->x, "K05: the gate must be a RAW_BF16 tensor with an input");
    SPK_REQUIRE(rt, a->logits, "K05: the CUDA router needs a logits buffer unless logits_in is given");
    p.wide = p.d % 8u == 0 && ((uintptr_t)p.gate & 15u) == 0 && ((uintptr_t)p.x & 15u) == 0;
    if (sel > 8u && a->entry_rows && p.wide && kGateRows * p.d * 2u <= 48u * 1024u) {
      p.clear = a->groups ? 1u : 0u;
      spk_launch(rt, k_router_gate_rows, dim3((E + 2u * kGateWarps - 1u) / (2u * kGateWarps), (sel + kGateRows - 1u) / kGateRows), kGateWarps * 32u,
                 kGateRows * p.d * 2u, p);
      SPK_TRY(spk_launched(rt, "K05 router_gate_rows"));
    } else if (a->ctl) {
      for (uint32_t r = 0; r < sel; r += 8u) {
        RouterP q = p;
        q.x = p.x + (uint64_t)r * p.d;
        q.logits = p.logits + (uint64_t)r * E;
        const uint32_t m = sel - r < 8u ? sel - r : 8u, blocks = (E + kGateBlockWarps - 1u) / kGateBlockWarps;
        if (m == 1u)
          spk_launch(rt, k_router_gate<1, 12>, blocks, kGateBlockWarps * 32u, 0, q, m);
        else if (m <= 3u)
          spk_launch(rt, k_router_gate<3, 12>, blocks, kGateBlockWarps * 32u, 0, q, m);
        else
          spk_launch(rt, k_router_gate<8, 6>, blocks, kGateBlockWarps * 32u, 0, q, m);
        SPK_TRY(spk_launched(rt, "K05 router_gate"));
      }
    } else {
      SpkLinearArgs l = {};
      l.w = a->gate;
      l.x = a->x;
      l.y = a->logits;
      l.epilogue = SPK_EPI_F32;
      l.rows = a->rows;
      l.row_sel = SPK_ROWS_ALL;
      SPK_TRY(spk_linear_launch(rt, &l, "K05 router_gate", false, true));
    }
    p.src = (const float*)a->logits;
    p.logits = nullptr;
  } else if (a->logits == a->logits_in) {
    p.logits = nullptr;
  }

  const uint32_t smem = 4u * (8u * E + 3u * 256u + 8u);
  if (sel <= 8u) {
    spk_launch(rt, k_router_select, 1, 256, smem, p, sel, a->groups ? 1u : 0u);
    return spk_launched(rt, "K05 router_select");
  }
  if (a->groups && !p.clear) SPK_CUDA(rt, cudaMemsetAsync(p.g.tail, 0, (size_t)E * 4u, spk_stream(rt)));
  spk_launch(rt, k_router_select, (sel + 7u) / 8u, 256, smem, p, sel, 0u);
  SPK_TRY(spk_launched(rt, "K05 router_select"));
  if (a->groups) {
    spk_launch(rt, k_router_fill, (E + 7u) / 8u, 256, E * 4u, p);
    SPK_TRY(spk_launched(rt, "K05 router_fill"));
  }
  return SPK_OK;
}

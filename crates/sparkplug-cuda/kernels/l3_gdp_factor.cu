/* l3_gdp_factor.cu — lever L3, factor commit of the GDP state ring (sparkplug_m2.h, ROADMAP.md §5
 * item 9; src/levers/l3_factor_commit.rs is the oracle: decode_factor, materialize, Ring).
 *
 *   spk_m2_gdp_decode_factor  K09 itself (k09_gdp.cu, scan instantiated with kFactor = true): the
 *       prep kernel unchanged, then one scan block per head that loads its head's share of the
 *       full entry F = ring_base − commit_row and of the factor entries F + 1 … ring_base, replays
 *       them in order in registers, __syncthreads(), and only then runs the rows and stores: row 0
 *       in full to ring_base + 1, row r ≥ 1 as k̂[nh][dk] | v'[nh][dv] | e at the start of the
 *       head's share of ring_base + 1 + r, and every row's conv window in full. All ring loads of
 *       the launch precede all its ring stores: the prep kernel (the only reader of the base
 *       entry's conv window besides the scan) is an earlier launch; within the scan a block reads
 *       and writes only its own head's shares and its own head's conv channels, and the base
 *       entry is never a destination (rows ≤ ring_entries − 1).
 *   spk_m2_gdp_materialize    one block per head, the scan's thread mapping: load F, replay up to
 *       the target row, __syncthreads(), store — into `out` with the conv window of the target
 *       row's entry, or in place over the commit row's factors at ring_base (the block read that
 *       head's factors before the barrier; nothing else reads them in the launch).
 *
 * Bit identity per backend. The scan's update of an element is S = __fmul_rn(S, e), then for
 * j < nh in order S = __fmaf_rn(v'_j, k̂_j, S) with v'_j = __fmul_rn(__fsub_rn(v, S·k̂_j), β_j).
 * The record holds that e and k̂ (the prep kernel's values, which the scan read) and that v' (the
 * value the scan computed, identical across the lanes of a row: a butterfly sum of commutative
 * additions), and gdp::replay (k09_gdp.cuh) issues the same __fmul_rn and __fmaf_rn on them in
 * the same order. So a replayed state has the bits of the state the device K09 stored, and the
 * outputs of a factor decode are those of K09 on the full-state ring. There is one scan, shared
 * with K09, so the argument holds by construction.
 *
 * Graph capture (CUDA_KERNELS.md §1.2): commit_row, ring_base, ring_entries and the padding bit
 * are read on the device. The host can therefore not return UNSUPPORTED for a ring too small for
 * the step (rows > ring_entries − 1) or for a chain depth no step of the ring can leave; the
 * kernels then store nothing and raise SPK_CTL_NUMERIC_FAULT, which K14 carries to the host, as
 * they do for a materialisation past the commit row or in place for another row. A padding entry
 * (SPK_CTL_IN_PADDING) computes its outputs and stores nothing in the ring.
 */
#include "k09_gdp.cuh"

namespace {

struct MatP {
  const SpkStepCtl* ctl;
  const SpkSlotView* slot;
  uint8_t* out;        /* destination record, or null: in place at ring_base */
  uint16_t* out_win;   /* its conv window, resolved on the host; null in place */
  uint64_t ring_offset, s_bytes;
  uint32_t reserved, dk, dv, nh, qd, kd, tpr, tpr_log2;
};

__global__ void __launch_bounds__(gdp::kScanThreads) k_gdp_materialize(MatP p) {
  const uint32_t tid = threadIdx.x, hh = blockIdx.x;
  const uint32_t row = tid >> p.tpr_log2, part = tid & (p.tpr - 1u), tpr = p.tpr;
  const bool live = row < p.dv;
  const uint32_t arow = live ? row : 0u;
  const SpkStepCtl* ctl = p.ctl;
  const SpkSlotView* sv = p.slot;
  const uint32_t entries = sv->ring_entries, cr = ctl->commit_row;
  const uint32_t target = p.reserved == 0u ? cr : p.reserved - 1u;
  /* Uniform over the grid: every thread leaves, or none does. */
  if (entries < 2u || cr > entries - 2u || target > cr || (p.out == nullptr && target != cr)) {
    if (hh == 0u && tid == 0u) atomicOr((uint32_t*)&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);
    return;
  }
  uint8_t* const ring = (uint8_t*)sv->ring;
  const uint64_t stride = sv->recurrent_bytes;
  const uint32_t full = ctl->ring_base % entries + entries - cr; /* entry F, before the modulo */
  const uint64_t soff = ((uint64_t)(hh * p.dv + arow) * p.dk + part) * 4u;
  const uint64_t hoff = gdp::head_share(hh, p.dk, p.dv);
  float S[gdp::kEpt];
  {
    const float* s = (const float*)(ring + (uint64_t)(full % entries) * stride + p.ring_offset + soff);
#pragma unroll
    for (uint32_t i = 0; i < gdp::kEpt; i++) S[i] = s[i * tpr];
  }
  for (uint32_t t = 1; t <= target; t++)
    gdp::replay(S, (const float*)(ring + (uint64_t)((full + t) % entries) * stride + p.ring_offset + hoff), arow, part, tpr, p.dk, p.dv, p.nh);
  /* In place, the destination is the commit row's entry, whose factors this block just read. */
  __syncthreads();
  uint8_t* const dst = p.out != nullptr ? p.out : ring + (uint64_t)((full + cr) % entries) * stride + p.ring_offset;
  if (live) {
    float* s = (float*)(dst + soff);
#pragma unroll
    for (uint32_t i = 0; i < gdp::kEpt; i++) s[i * tpr] = S[i];
  }
  if (p.out_win == nullptr) return;
  /* The target row's conv window, this head's channels as K09 assigns them: q, k, v. */
  const uint16_t* win = (const uint16_t*)(ring + (uint64_t)((full + target) % entries) * stride + p.ring_offset + p.s_bytes);
  const uint32_t kc = p.nh * p.dk, hch = p.dk + kc + p.nh * p.dv;
  for (uint32_t c = tid; c < hch; c += blockDim.x) {
    const uint32_t i = c < p.dk ? hh * p.dk + c : c < p.dk + kc ? p.qd + hh * kc + (c - p.dk) : p.qd + p.kd + hh * p.nh * p.dv + (c - p.dk - kc);
#pragma unroll
    for (uint32_t k = 0; k < 3u; k++) p.out_win[(uint64_t)i * 3u + k] = win[(uint64_t)i * 3u + k];
  }
}

/* What both entry points require of the call, beyond K09's own checks. */
SpkStatus check_factor_call(SpkRt* rt, const SpkGdpDecodeArgs* a, const char* fam) {
  SPK_REQUIRE(rt, a->ctl && a->slot, "%s: needs the step control block and the active-slot record", fam);
  SPK_REQUIRE(rt, a->heads > 0 && a->key_dim > 0 && a->value_dim > 0 && a->householder > 0, "%s: empty mixer geometry", fam);
  const uint64_t ff = gdp::factor_floats(a->householder, a->key_dim, a->value_dim);
  if (ff > (uint64_t)a->value_dim * a->key_dim)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: a factor record (%llu floats) does not fit a head's state (%u floats)", fam, (unsigned long long)ff,
                    a->value_dim * a->key_dim);
  return SPK_OK;
}

}  // namespace

extern "C" SpkStatus spk_m2_gdp_decode_factor(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  const char* fam = "spk_m2_gdp_decode_factor";
  SPK_ARGS(rt, a, "spk_m2_gdp_decode_factor");
  SPK_TRY(check_factor_call(rt, a, fam));
  SPK_REQUIRE(rt, a->rows > 0, "%s: no rows", fam);
  /* rows ≤ ring_entries − 1 is checked on the device; this is the bound of any decode step. */
  if (a->rows > SPK_SG_MAX_ENTRIES)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: %u rows; a decode step has at most %u", fam, a->rows, (uint32_t)SPK_SG_MAX_ENTRIES);
  return spk_gdp_decode_launch(rt, a, true, fam);
}

extern "C" SpkStatus spk_m2_gdp_materialize(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  const char* fam = "spk_m2_gdp_materialize";
  SPK_ARGS(rt, a, "spk_m2_gdp_materialize");
  SPK_TRY(check_factor_call(rt, a, fam));
  MatP p = {};
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.out = (uint8_t*)a->out;
  p.ring_offset = a->ring_offset;
  p.reserved = a->reserved;
  p.dk = a->key_dim;
  p.dv = a->value_dim;
  p.nh = a->householder;
  /* K09's thread mapping and its limits. */
  p.tpr = p.dk / gdp::kEpt;
  const uint32_t threads = (uint32_t)spk_up((uint64_t)p.dv * p.tpr, 32);
  if (p.dk % gdp::kEpt != 0 || (p.tpr & (p.tpr - 1u)) != 0 || p.tpr > 32u || threads > gdp::kScanThreads || p.ring_offset % 4u != 0 || ((uintptr_t)p.out & 3u) != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "%s: key dimension %u, value dimension %u or state alignment is outside what the kernel handles", fam, p.dk, p.dv);
  while ((1u << p.tpr_log2) < p.tpr) p.tpr_log2++;
  p.qd = a->heads * p.dk;
  p.kd = a->heads * p.nh * p.dk;
  p.s_bytes = (uint64_t)a->heads * p.dv * p.dk * 4u;
  p.out_win = p.out != nullptr ? (uint16_t*)(p.out + p.s_bytes) : nullptr;
  k_gdp_materialize<<<a->heads, threads, 0, spk_stream(rt)>>>(p);
  return spk_launched(rt, "L3 gdp_materialize");
}

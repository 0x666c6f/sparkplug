/* k09_gdp.cuh — what K09 (k09_gdp.cu) shares with its factor-commit variant, lever L3
 * (l3_gdp_factor.cu; sparkplug_m2.h, src/levers/l3_factor_commit.rs is the oracle).
 *
 * The factor-commit decode is K09's own scan kernel, instantiated with kFactor = true: the same
 * prep kernel, the same recurrence, the same operations in the same order, only the ring load
 * (full entry ring_base − commit_row, then the factor entries after it replayed) and the ring
 * stores (row 0 in full, later rows as factors) differ. So a state the factor decode replays has
 * the bits of the state the device K09 would have stored, by construction: there is one scan.
 *
 * The replay below is the update of k_gdp_scan with its operands read from a factor record
 * instead of computed: `S ← e·S` as __fmul_rn(S, e), then per Householder step j in order
 * `S[a, b] += v'[j][a]·k̂[j][b]` as __fmaf_rn(v', k̂, S) — the two instructions the scan issues
 * for the same element, on the same values (the scan's e and k̂ are what the record holds, and v'
 * is the number the scan computed and used). The replay is element-wise, so the bits do not
 * depend on which thread owns an element; the users keep the scan's mapping for coalescing.
 */
#ifndef SPARKPLUG_K09_GDP_CUH
#define SPARKPLUG_K09_GDP_CUH

#include "common.cuh"

#include "sparkplug_m2.h"

namespace gdp {

const uint32_t kEpt = 8;          /* state elements per thread */
const uint32_t kScanThreads = 1024;

/* f32 values of one head's factor record: k̂[nh][dk] | v'[nh][dv] | e. */
__host__ __device__ __forceinline__ uint64_t factor_floats(uint32_t nh, uint32_t dk, uint32_t dv) {
  return (uint64_t)nh * ((uint64_t)dk + dv) + 1u;
}

/* Byte offset of head hh's share of a mixer's block in a ring entry: the factor record starts it. */
__device__ __forceinline__ uint64_t head_share(uint32_t hh, uint32_t dk, uint32_t dv) { return (uint64_t)hh * dv * dk * 4u; }

/* Applies one factor record `f` to a thread's kEpt elements of state row `row` (elements
 * part + i·tpr, as k_gdp_scan holds them). */
__device__ __forceinline__ void replay(float* S, const float* f, uint32_t row, uint32_t part, uint32_t tpr, uint32_t dk, uint32_t dv, uint32_t nh) {
  const float e = f[(uint64_t)nh * (dk + dv)];
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
  for (uint32_t j = 0; j < nh; j++) {
    const float vp = f[nh * dk + j * dv + row];
    const float* kp = f + j * dk + part;
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, kp[i * tpr], S[i]);
  }
}

}  // namespace gdp

/* K09's decode launch (k09_gdp.cu). factor = false is spk_k_gdp_decode; factor = true runs the
 * scan with factor commit and is what spk_m2_gdp_decode_factor launches once it has checked what
 * only it requires. `fam` names the caller in error messages. */
SpkStatus spk_gdp_decode_launch(SpkRt* rt, const SpkGdpDecodeArgs* a, bool factor, const char* fam);

#endif /* SPARKPLUG_K09_GDP_CUH */

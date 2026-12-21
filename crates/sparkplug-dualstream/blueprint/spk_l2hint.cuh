/* L2-hinted loads for weight streams on sm_121a (ADR-013 §5).
 *
 * Blueprint for the GPU worker, not built by the workspace. The asm text of every helper is
 * generated and checked by crates/sparkplug-dualstream/src/l2hint.rs: its tests fail if a string
 * here drifts from the generator, and with SPARKPLUG_CUDA_BIN set they compile this header with
 * nvcc for sm_121a and check the SASS keeps each hint. That is CPU only and runs nothing on the
 * device. Whether the hints are faster on GB10 is [UNVERIFIED].
 *
 * Rules of use:
 *  - Weights only. No kernel writes a weight, so these loads may be issued before spk_pdl_wait()
 *    (common.cuh), like spk_prefetch_l2. Activations and state written by earlier kernels keep the
 *    loads they have, after the wait.
 *  - A policy is a uniform 64-bit register: make it once per kernel with spk_l2_policy_evict_first
 *    and pass it to every hinted 16-byte load.
 *  - The 16-byte helpers need 16-byte alignment; spk_ld_stream32 needs 32-byte alignment.
 *  - Which helper a tensor takes is l2hint::choose over l2hint::DECODE_K2: 256-byte blocks for
 *    contiguous streams, sectors only for the 528-byte KV-row gather, evict-first for streams of
 *    4 MiB or more a step. */
#pragma once
#include <cstdint>

/* The policy of a load whose lines L2 evicts first. */
__device__ __forceinline__ uint64_t spk_l2_policy_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

/* The policy of a load whose lines L2 keeps longest. Experimental: Rules::evict_last is off. */
__device__ __forceinline__ uint64_t spk_l2_policy_evict_last() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

/* 16 bytes of a weight stream: a miss fetches the 256-byte block around it, the lines leave L2
 * first (policy from spk_l2_policy_evict_first). K03 tiles, experts, the router gate, the Q2 screen,
 * the GDP state reads, the index-key scan. */
__device__ __forceinline__ uint4 spk_ld_stream16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* 32 bytes of a weight stream in one 256-bit load, evict-first without a policy register. */
struct spk_u32x8 {
  uint32_t v[8];
};
__device__ __forceinline__ spk_u32x8 spk_ld_stream32(const void* ptr) {
  spk_u32x8 r;
  asm("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

/* 16 bytes of a short gathered row (the DSA KV rows, 528 B): 32-byte sectors only, evict-first.
 * 64-byte blocks would add 6.1 % to the gather. */
__device__ __forceinline__ uint4 spk_ld_gather16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* 16 bytes of a small read: 256-byte blocks, normal priority (rescore tiles, embedding rows). */
__device__ __forceinline__ uint4 spk_ld_block16(const void* ptr) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

/* 16 bytes L2 should keep (policy from spk_l2_policy_evict_last). Experimental, see above. */
__device__ __forceinline__ uint4 spk_ld_keep16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

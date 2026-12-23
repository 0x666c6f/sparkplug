/* spk_l2hint.cuh — global loads that tell L2 what they read, for sm_121a (ADR-013 §5). common.cuh
 * includes it; which tensor takes which load is l2hint::choose over l2hint::DECODE_K2.
 *
 * The asm text of every helper is what crates/sparkplug-dualstream/src/l2hint.rs generates: a test
 * there fails if a string here is another one. With SPARKPLUG_CUDA_BIN set its tests also compile
 * this header for sm_121a and look for each hint in the machine code, which needs no device.
 *
 * Rules of use:
 *  - The number in a name is the bytes a thread loads, and the address must be a multiple of it.
 *  - Weights, which no kernel writes, are loaded with `.nc`, by an asm that is not volatile. The PTX
 *    memory model does not cover such a load: ptxas moves it over spk_pdl_wait(), mostly behind it,
 *    but in front of it beside a load whose value is used there, and of two loads of one address, one
 *    on each side of the wait, nvcc keeps the first. For what a kernel of the step writes
 *    (activations, KV rows, the control block) either is a stale read: no such helper may load it.
 *  - What has to stay on its side of the wait is a volatile ld.global: weights that a kernel wants on
 *    their way before it (*_early), and state that a kernel of the step wrote, after it
 *    (spk_ld_gather16, spk_ld_keep16_ordered). Activations keep the loads they have, after the wait.
 *  - A policy is a uniform 64-bit register: a kernel makes it once, before spk_pdl_wait(), and
 *    passes it to every load that takes one. */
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

/* A weight stream that a step reads once: a miss fetches the 256-byte block around it, and its lines
 * leave L2 first (policy from spk_l2_policy_evict_first). A warp is served one 128-byte line at a
 * time whatever the width of its loads (CUDA_KERNELS.md §1.2), so the width is the operand's: 4 or 8
 * bytes in the tiles and the expert records, where a thread's word is its part of an MMA operand, and
 * 16 in the router gate and the Q2 screen. */
__device__ __forceinline__ uint32_t spk_ld_stream4(const void* ptr, uint64_t policy) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(policy));
  return v;
}
__device__ __forceinline__ unsigned long long spk_ld_stream8(const void* ptr, uint64_t policy) {
  unsigned long long v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b64 %0, [%1], %2;" : "=l"(v) : "l"(ptr), "l"(policy));
  return v;
}
__device__ __forceinline__ uint4 spk_ld_stream16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* The same for a kernel's first words, which it asks for before spk_pdl_wait(). */
__device__ __forceinline__ uint4 spk_ld_stream16_early(const void* ptr, uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* 32 bytes of such a stream in one load, which needs no policy register. No kernel uses it yet. */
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

/* 16 bytes of a short row somewhere in a large tensor (the DSA KV rows, 528 bytes): only the 32-byte
 * sectors it touches, evicted first. 64-byte blocks would add 6.1% to the gather, 256-byte ones 42%.
 * K11 appends to these rows in the same step: this load stays behind the wait. */
__device__ __forceinline__ uint4 spk_ld_gather16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* Weights by the 256-byte block at normal priority: small reads, and what a launch reads from L2
 * again (router_gate_rows). */
__device__ __forceinline__ uint32_t spk_ld_block4(const void* ptr) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ unsigned long long spk_ld_block8(const void* ptr) {
  unsigned long long v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.b64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint4 spk_ld_block16(const void* ptr) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint4 spk_ld_block16_early(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

/* 16 bytes of weights L2 should keep (policy from spk_l2_policy_evict_last). Experimental, see above.
 * Weights only: it is `.nc`, so never activations or other state, on either side of spk_pdl_wait(). */
__device__ __forceinline__ uint4 spk_ld_keep16(const void* ptr, uint64_t policy) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

/* The same hint for what a kernel of the step wrote (activations, KV rows), loaded behind
 * spk_pdl_wait(). Which lines L2 keeps is in the policy, so the statement is that of the evict-first
 * stream: volatile and without `.nc`, it stays on its side of the wait, also beside a load of the same
 * address on the other side. What this thread itself stored takes a plain load. */
__device__ __forceinline__ uint4 spk_ld_keep16_ordered(const void* ptr, uint64_t policy) { return spk_ld_stream16_early(ptr, policy); }

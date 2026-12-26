/* common.cuh — what every kernel file shares: number formats, the step control block as the
 * device sees it, and launch plumbing. Kernel files include this and nothing else of the runtime.
 *
 * Numerics mirror sparkplug-core::numerics bit for bit where a family is specified as exact:
 * BF16 and FP16 conversions round to nearest even; `__fadd_rn` / `__fmul_rn` are used wherever
 * the reference's operation order must survive the compiler (they are never contracted to FMA).
 */
#ifndef SPARKPLUG_COMMON_CUH
#define SPARKPLUG_COMMON_CUH

#include <cuda_fp16.h>

#include <utility>

#include "../shim/rt_internal.h"
#include "spk_l2hint.cuh"

/* ---- number formats ---------------------------------------------------------------------- */

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

/* f32 → BF16, round to nearest even; NaN stays NaN (numerics::f32_to_bf16). */
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((b >> 16) | 0x0040u);
  const uint32_t lsb = (b >> 16) & 1u;
  return (uint16_t)((b + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float round_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }

__device__ __forceinline__ float f16_to_f32(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f32_to_f16(float x) { return __half_as_ushort(__float2half_rn(x)); }

/* BF16 pair (one u32 load) → an FP16 pair for a tensor-core operand. */
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
  const uint32_t lo = f32_to_f16(bf16_to_f32((uint16_t)(v & 0xFFFFu)));
  const uint32_t hi = f32_to_f16(bf16_to_f32((uint16_t)(v >> 16)));
  return lo | (hi << 16);
}

/* The dense MLP's clamped ReLU² (numerics::clamped_relu2_bf16): the clamped value is rounded to
 * BF16 before squaring and the square is rounded to BF16 again. */
__device__ __forceinline__ float clamped_relu2_bf16(float x, float scale) {
  const float c = round_bf16(scale * tanhf(x / scale));
  const float r = fmaxf(c, 0.0f);
  return round_bf16(__fmul_rn(r, r));
}

/* The routed experts' clamped ReLU², FP32 throughout (numerics::clamped_relu2_f32). */
__device__ __forceinline__ float clamped_relu2_f32(float x, float scale) {
  const float c = scale * tanhf(x / scale);
  const float r = fmaxf(c, 0.0f);
  return r * r;
}

/* `s · tanhf(max(x, 0) / s)`, what both functions above square, for an `s` that is a power of two: the steps of tanhf on
 * values that keep the factor s. A power of two moves exponents only, so every step rounds as its counterpart in tanhf
 * does and the result is the same bit for bit, in less than half the instructions: the division, the scaling back, the
 * sign and a compare are gone. tanhf(u) is 1 − 2 / (2^(2.88539·u) + 1) from u = 0.6 on, and u + u·z·P(z) with z = u² below.
 * `set` says whether it takes a scale. For the ten it takes, all 2^32 values of x gave the bits of the functions above
 * (CUDA 13.0); tests/prefill.rs holds the prefill's activation to the step kernels' over every BF16. */
struct ClampP {
  float ex, two, s, from, c0, c1, c2, c3;
  __host__ bool set(float scale) {
    bool power = false;
    for (float q = 0.5f; q <= 256.0f; q *= 2.0f) power = power || q == scale;
    s = power ? scale : 0.0f;
    const float i = power ? 1.0f / scale : 0.0f, i2 = i * i;
    ex = 0x1.715476p+1f * i;
    two = -2.0f * s;
    from = 0x1.333334p-1f * s;
    c0 = 0x1.01e104p-6f * i2 * i2 * i2 * i2;
    c1 = -0x1.ac795cp-5f * i2 * i2 * i2;
    c2 = 0x1.10b282p-3f * i2 * i2;
    c3 = -0x1.5553dap-2f * i2;
    return power;
  }
};
__device__ __forceinline__ float clamp_tanh(float x, const ClampP& c) {
  x = fmaxf(x, 0.0f);
  float e, q;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * c.ex));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(e + 1.0f));
  const float z = x * x;
  float t = fmaf(z, c.c0, c.c1);
  t = fmaf(t, z, c.c2);
  t = fmaf(t, z, c.c3);
  t = t * z;
  return x >= c.from ? fmaf(q, c.two, c.s) : fmaf(t, x, x);
}

/* Two FP32 values as a pair, `lo` in the low half: FP16 as f32_to_f16 rounds them, and BF16 as f32_to_bf16 does unless one
 * is a NaN, whose payload this conversion drops. */
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_bf16_finite(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  if (lo != lo || hi != hi) return (uint32_t)f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16);
  return pack_bf16_finite(lo, hi);
}

/* clamped_relu2_bf16 of two values rounded to BF16, as a pair. A NaN gives 0 whatever its payload. */
__device__ __forceinline__ uint32_t clamped_relu2_pair(float lo, float hi, const ClampP& c) {
  const uint32_t x = pack_bf16_finite(lo, hi);
  const uint32_t r = pack_bf16_finite(clamp_tanh(__uint_as_float(x << 16), c), clamp_tanh(__uint_as_float(x & 0xFFFF0000u), c));
  const float a = __uint_as_float(r << 16), b = __uint_as_float(r & 0xFFFF0000u);
  return pack_bf16_finite(__fmul_rn(a, a), __fmul_rn(b, b));
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

/* 1.0f / y for |y| from 2^-60 to 2^100, sqrtf(y) for y in that range and siluf(x) for |x| < 64, without the branch to a slow
 * path that the compiler puts into every division and square root: a loop over many values then stays one block, whose
 * latencies overlap. A division and a square root are correctly rounded and so are these, hence the same bits (checked for every
 * float of the ranges). Outside them a caller takes the plain functions. */
__device__ __forceinline__ float rcp_in_range(float y) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  return __fmaf_rn(r, __fmaf_rn(-y, r, 1.0f), r);
}
__device__ __forceinline__ float sqrt_in_range(float y) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  const float s = __fmul_rn(y, r);
  return __fmaf_rn(__fmaf_rn(-s, s, y), __fmul_rn(0.5f, r), s);
}
__device__ __forceinline__ float silu_in_range(float x) { return x * rcp_in_range(1.0f + expf(-x)); }

/* ---- tensor core --------------------------------------------------------------------------- */

/* D(16×8, f32) += A(16×16, f16, row-major fragment) · B(16×8, f16, column-major fragment).
 * Fragment maps (lane l, WEIGHT_FORMAT.md §6.2):
 *   A: a[i] = elements 2i, 2i+1 → row l/4 + 8·(i%2), columns 2(l%4) + {0,1} + 8·(i/2)
 *   B: b[0] = rows 2(l%4) + {0,1}, b[1] = rows 8 + 2(l%4) + {0,1}; column l/4
 *   C: c[0], c[1] = row l/4, columns 2(l%4) + {0,1}; c[2], c[3] = row l/4 + 8, same columns */
__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/* ---- asynchronous copies ------------------------------------------------------------------ */

/* Asynchronous copies global → shared (cp.async): a thread waits for its own copies only at
 * cp_wait, and a barrier after that makes every thread's copies visible to the block. */
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}
/* The same with the first `n` bytes of the source (n ≤ the copy's size) and zeros after them: n = 0
 * fills the destination with zeros and reads nothing. */
__device__ __forceinline__ void cp_async16z(void* dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async4z(void* dst, const void* src, uint32_t n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

/* ---- launch plumbing ----------------------------------------------------------------------- */

/* Programmatic dependent launch. Every kernel is launched with programmatic stream serialization
 * (spk_launch) and starts with spk_pdl_entry: it waits until the grid before it has completed and
 * its writes are visible (griddepcontrol.wait), then lets the next grid launch
 * (griddepcontrol.launch_dependents). The next kernel's blocks therefore become resident during
 * this one's tail and are waiting when it ends, instead of being launched after it. Nothing reads
 * a predecessor's output before the wait; a kernel that streams weights, which no kernel writes,
 * may request them first (spk_pdl_wait / spk_pdl_trigger separately). Without the launch
 * attribute both instructions are no-ops.
 *
 * Behind the wait a predecessor's output takes a plain load, never `.nc`, which the wait does not
 * order (spk_l2hint.cuh). So no __ldg, and no `const T* __restrict__` parameter of a kernel: nvcc
 * loads through one with `.nc` by itself. Both are for weights. */
__device__ __forceinline__ void spk_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void spk_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void spk_pdl_entry() {
  spk_pdl_wait();
  spk_pdl_trigger();
}

/* Requests the lines of [base, base + bytes) into L2, lane i taking lines i, i + n, …: weights a
 * kernel will stream, asked for before spk_pdl_wait. */
__device__ __forceinline__ void spk_prefetch_l2(const void* base, uint64_t bytes, uint32_t i, uint32_t n) {
  const uint8_t* b = (const uint8_t*)((uintptr_t)base & ~(uintptr_t)127u);
  const uint64_t end = (uint64_t)((const uint8_t*)base - b) + bytes;
  for (uint64_t o = (uint64_t)i * 128u; o < end; o += (uint64_t)n * 128u) asm volatile("prefetch.global.L2 [%0];" ::"l"(b + o));
}

/* Loads of a weight stream with an L2 hint (ADR-013 §5, gate G-L2), by the helpers of spk_l2hint.cuh.
 * Weights only: no kernel writes them, so the asm reads no memory the compiler tracks and may move
 * above spk_pdl_wait. MODE:
 *   0  __ldg (the non-coherent path, no hint)
 *   1  spk_ld_block*: a miss fetches the 256-byte block around the line
 *   2  spk_ld_stream*: as 1, and the lines leave L2 first
 *   3  a plain load (what the compiler emits for `*p`)
 * A family's mode is a build define (SPK_L2HINT_K03, _K05, _K06, _K12, _K13, _L1), set through
 * SPARKPLUG_NVCC_FLAGS for an A/B; -DSPK_L2_HINTS=0 makes 0, the machine code without hints, the
 * default of them all. K03's decode kernels and K06's line kernel take mode 2, which measured +1.6% on
 * the K = 2 step (M2_NOTES.md §9). So does K13's screen where it reads whole lines (up to 8 rows,
 * §14); the draft head's keeps mode 0, where the hint measured nothing. K05's gate and K12's KV rows
 * (spk_ld_gather16) have a hint that has not been measured. */
#ifndef SPK_L2_HINTS
#define SPK_L2_HINTS 1
#endif

/* The policy of the loads of a mode: a kernel makes it once, before spk_pdl_wait, as
 *   const uint64_t l2_policy = spk_l2_policy<SPK_L2HINT_K06>();
 * and every load takes it. Only mode 2 has one. */
template <int MODE>
__device__ __forceinline__ uint64_t spk_l2_policy() {
  if constexpr (MODE == 2) {
    return spk_l2_policy_evict_first();
  } else {
    return 0u;
  }
}
template <int MODE>
__device__ __forceinline__ uint32_t spk_ld_weight(const uint32_t* p, uint64_t policy) {
  if constexpr (MODE == 0) {
    return __ldg(p);
  } else if constexpr (MODE == 1) {
    return spk_ld_block4(p);
  } else if constexpr (MODE == 2) {
    return spk_ld_stream4(p, policy);
  } else {
    return *p;
  }
}
template <int MODE>
__device__ __forceinline__ unsigned long long spk_ld_weight(const unsigned long long* p, uint64_t policy) {
  if constexpr (MODE == 0) {
    return __ldg(p);
  } else if constexpr (MODE == 1) {
    return spk_ld_block8(p);
  } else if constexpr (MODE == 2) {
    return spk_ld_stream8(p, policy);
  } else {
    return *p;
  }
}
template <int MODE>
__device__ __forceinline__ uint4 spk_ld_weight(const uint4* p, uint64_t policy) {
  if constexpr (MODE == 0) {
    return __ldg(p);
  } else if constexpr (MODE == 1) {
    return spk_ld_block16(p);
  } else if constexpr (MODE == 2) {
    return spk_ld_stream16(p, policy);
  } else {
    return *p;
  }
}
/* The same for a kernel's first weights, asked for before spk_pdl_wait. With a hint they are in front of
 * it in the machine code too; ptxas may put mode 0's behind it (spk_l2hint.cuh). */
template <int MODE>
__device__ __forceinline__ uint4 spk_ld_weight_early(const uint4* p, uint64_t policy) {
  if constexpr (MODE == 1) {
    return spk_ld_block16_early(p);
  } else if constexpr (MODE == 2) {
    return spk_ld_stream16_early(p, policy);
  } else {
    return spk_ld_weight<MODE>(p, policy);
  }
}
/* What `l2_policy` is in a function that has not made one: each of its loads makes its own. */
enum class SpkL2PolicyPerLoad {};
constexpr SpkL2PolicyPerLoad l2_policy{};
template <int MODE, class T>
__device__ __forceinline__ T spk_ld_weight(const T* p, SpkL2PolicyPerLoad = l2_policy) {
  return spk_ld_weight<MODE>(p, spk_l2_policy<MODE>());
}

/* The stream a launch goes to: the side stream while the runtime's lane is the side (spk_rt_lane,
 * ADR-013 §3), the runtime's stream otherwise. Every launcher launches on it. */
static inline cudaStream_t spk_stream(SpkRt* rt) { return rt->lane ? rt->side : rt->stream; }

template <typename... KArgs, typename... Args>
static inline void spk_launch_as(SpkRt* rt, bool dependent, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, Args&&... args) {
  cudaLaunchAttribute at[2];
  unsigned n = 0;
  if (dependent && rt->pdl) {
    at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (rt->lane && rt->side_prio) {
    at[n].id = cudaLaunchAttributePriority;
    at[n++].val.priority = rt->side_prio;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = spk_stream(rt);
  cfg.attrs = at;
  cfg.numAttrs = n;
  (void)cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

template <typename... KArgs, typename... Args>
static inline void spk_launch(SpkRt* rt, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, Args&&... args) {
  spk_launch_as(rt, true, kernel, grid, block, smem, std::forward<Args>(args)...);
}

/* The same without the attribute: the grid is placed once the grid before it has left the device,
 * and spk_pdl_entry is a no-op in it. For a grid that is sized to fill every SM and whose blocks
 * are not equal work (the expert stages: a persistent grid that pulls items). Placed early, into
 * the slots the grid before it frees one by one, such a grid ran slower than placed on an empty
 * device (M2_NOTES.md §7). */
template <typename... KArgs, typename... Args>
static inline void spk_launch_alone(SpkRt* rt, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, Args&&... args) {
  spk_launch_as(rt, false, kernel, grid, block, smem, std::forward<Args>(args)...);
}

#define SPK_ARGS(rt, a, name)                                                          \
  do {                                                                                 \
    if (!(rt)) return SPK_E_INVALID;                                                   \
    if (!(a)) return spk_fail((rt), SPK_E_INVALID, name ": null arguments");           \
  } while (0)

/* The dense linear launch K03 and K04 share with K05's gate without a control block and the full head of
 * K13 (k03_linear.cu). `steps`: the rows are a step program's. `router_gate`: K05's gate without a control
 * block, whose single Nano row has a BF16 tile kernel of its own. A row has the bits it has alone either
 * way, but not the same ones. */
SpkStatus spk_linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what, bool steps, bool router_gate = false);

/* Element m of rows `stride` bytes apart. The stride is a 64-bit kernel parameter, never a constant
 * the compiler could turn into a shift: see SpkGroupsView below for what ptxas does with one. */
template <class T>
__host__ __device__ __forceinline__ T* row_at(T* base, uint64_t stride, uint32_t m) {
  return (T*)((uintptr_t)base + stride * (uint64_t)m);
}

/* The record of position `pos` in a slot's KV arrays: `pos` itself, or through the slot's page table
 * (ADR-017 §4). The entry is widened before the shift, so a record is 64 bits from its first use, and the
 * table is a pointer the kernel loaded: an address made of it is not a sum of two parameters (see
 * SpkGroupsView below). A record of an unmapped page has SPK_KV_PAGE_UNMAPPED above the shift. */
__device__ __forceinline__ uint64_t spk_kv_row(const SpkSlotView* sv, uint64_t pos) {
  const uint32_t* t = sv->page_table;
  return t ? ((uint64_t)t[pos >> SPK_KV_PAGE_SHIFT] << SPK_KV_PAGE_SHIFT) | (pos & ((1u << SPK_KV_PAGE_SHIFT) - 1u)) : pos;
}

/* K13's Q2 screen and exact rescore, SPK_HEAD_SCREEN | SPK_HEAD_RESCORE (k13_screen.cu). */
SpkStatus spk_head_q2_screen(SpkRt* rt, const SpkHeadArgs* a);

/* The last stage of K06–K08 (k06_experts.cu `k_expert_reduce`), shared with L2: zero-fills the
 * slots of a->y still marked absent by the W1 stage, then, unless a->flags bit 0, writes
 * a->out[row] = RMSNorm(Σ_slots y) with a->latent_norm_weight and a->eps; a->rows blocks. The
 * caller has validated the arguments, and k_lat <= 8192. */
SpkStatus spk_expert_reduce_launch(SpkRt* rt, const SpkExpertArgs* a, uint32_t k_lat);

/* The arrays of a Groups record (geometry::GroupsLayout):
 * `i32 size; i32 expert[limit]; i32 count[limit]; i32 token[slots]; i32 slot[slots]; f32 weight[slots]`.
 *
 * Launchers resolve them on the host and pass pointers. Kernels must not derive a global address
 * as `pointer parameter + parameter · scale`: ptxas 13.0.88 for sm_121a can lower that 64-bit
 * sum, when both operands live in uniform registers, to a 32-bit `ULEA` with a zero high word —
 * the load then faults (M1_NOTES.md, "ptxas uniform LEA"). build.rs scans the SASS for it. */
struct SpkGroupsView {
  int32_t* size;
  int32_t* expert;
  int32_t* count;
  int32_t* token;
  int32_t* slot;
  float* weight;
  uint32_t* tail;       /* the unused entries past rows·top_k of weight[]: launcher scratch */
  uint32_t limit, slots;
};

static inline SpkGroupsView spk_groups_view(const void* groups, uint32_t n_experts, uint32_t rows, uint32_t top_k) {
  SpkGroupsView v;
  v.limit = n_experts + (rows * top_k + 15u) / 16u;
  v.slots = n_experts * 32u + rows * top_k;
  v.size = (int32_t*)groups;
  v.expert = v.size + 1;
  v.count = v.expert + v.limit;
  v.token = v.count + v.limit;
  v.slot = v.token + v.slots;
  v.weight = (float*)(v.slot + v.slots);
  v.tail = (uint32_t*)(v.weight + (uint64_t)rows * top_k);
  return v;
}

/* Rounds x up to a multiple of a. */
static inline uint64_t spk_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

#endif /* SPARKPLUG_COMMON_CUH */

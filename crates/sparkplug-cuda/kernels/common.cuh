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

#include "../shim/rt_internal.h"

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

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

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

/* ---- launch plumbing ----------------------------------------------------------------------- */

#define SPK_ARGS(rt, a, name)                                                          \
  do {                                                                                 \
    if (!(rt)) return SPK_E_INVALID;                                                   \
    if (!(a)) return spk_fail((rt), SPK_E_INVALID, name ": null arguments");           \
  } while (0)

/* The dense linear launch shared by K03, K04 and the full head of K13 (k03_linear.cu). */
SpkStatus spk_linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what);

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

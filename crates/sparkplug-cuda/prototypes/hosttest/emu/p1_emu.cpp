/* p1_emu.cpp — ../../p1_mxf4/p1_experts.cu for the CPU, and what tests/p1.rs calls. */
#include "cuda_emu.h"

/* Where the kernels' `extern __shared__` arrays are. */
namespace {
constexpr size_t kRegion = 128u << 10;
alignas(128) thread_local uint8_t sm[kRegion];
alignas(128) thread_local uint32_t pre[kRegion / 4u];
}  // namespace

#include "../../p1_mxf4/p1_experts.cu"
#include "../../p1_mxf4/probe.cuh"

thread_local int p1::emu_rounding = 0;

namespace {

template <class F>
void with_digits(uint32_t d, F&& f) {
  switch (d) {
    case 1: return f(std::integral_constant<uint32_t, 1>{});
    case 2: return f(std::integral_constant<uint32_t, 2>{});
    case 3: return f(std::integral_constant<uint32_t, 3>{});
    case 4: return f(std::integral_constant<uint32_t, 4>{});
  }
  emu::stop("1 to 4 digits");
}

}  // namespace

/* The last stage is production's kernel (k06_experts.cu); here its definition from reference/k06.rs. */
SpkStatus spk_expert_reduce_launch(SpkRt*, const SpkExpertArgs* a, uint32_t k_lat) {
  float* y = (float*)a->y;
  for (uint64_t i = 0; i < (uint64_t)a->rows * a->top_k; i++)
    if (__float_as_uint(y[i * k_lat]) == kAbsent) memset(y + i * k_lat, 0, k_lat * 4ull);
  if (a->flags & 1u) return SPK_OK;
  std::vector<float> s(k_lat);
  for (uint32_t t = 0; t < a->rows; t++) {
    double sq = 0;
    for (uint32_t j = 0; j < k_lat; j++) {
      s[j] = 0;
      for (uint32_t k = 0; k < a->top_k; k++) s[j] += y[((uint64_t)t * a->top_k + k) * k_lat + j];
      sq += (double)s[j] * s[j];
    }
    const float r = 1.0f / sqrtf((float)(sq / k_lat) + a->eps);
    for (uint32_t j = 0; j < k_lat; j++) ((uint16_t*)a->out)[(uint64_t)t * k_lat + j] = f32_to_bf16(s[j] * r * bf16_to_f32(((const uint16_t*)a->latent_norm_weight)[j]));
  }
  return SPK_OK;
}

extern "C" {

void p1_emu_rounding(int mode) { p1::emu_rounding = mode; }

/* Each lane supplies one tagged row. Only the second block has a bad address in the two negative cases. */
void p1_emu_ldmatrix(uint64_t seed, uint32_t fault, uint32_t* out) {
  emu::shared_region(sm, kRegion);
  emu::B.rng = seed;
  constexpr uint32_t bytes = 64 * 16;
  emu::run_grid(2, 64, fault == 2 ? bytes + 8 : bytes, [&] {
    const uint32_t t = threadIdx.x, row = blockIdx.x * 64 + t;
    uint8_t* p = sm + t * 16;
    for (uint32_t j = 0; j < 4; j++) {
      const uint32_t tag = 0xABCD0000u | (row * 4 + j);
      memcpy(p + j * 4, &tag, 4);
    }
    __syncwarp();
    if (blockIdx.x == 1 && fault == 1 && t == 45) p += 8;
    if (blockIdx.x == 1 && fault == 2 && t == 6) p = sm + bytes;
    p1::ldmatrix_x4(out + row * 4, p);
  });
}

SpkStatus p1_emu_prefill(SpkRt* rt, const SpkExpertArgs* a, const SpkP1Scratch* s) {
  /* The padding kernel's shared array first; the GEMM's region is set by the launch that needs it. */
  emu::shared_region(sm, kRegion);
  emu::weights(a->experts.dev, a->experts.bytes);
  return spk_p1_mxfp4_prefill(rt, a, s);
}

void p1_emu_decode_a(const uint8_t* codes, const uint8_t* scales, uint32_t rows, uint32_t k, float* out) {
  emu::shared_region(sm, kRegion);
  emu::run_grid(rows / 16u, 32, 0, [&] { p1::k_decode_a(codes, scales, rows, k, out); });
}

void p1_emu_digits(uint32_t d, const uint16_t* x, uint32_t rows, uint32_t k, uint8_t* q, uint8_t* e) {
  emu::shared_region(sm, kRegion);
  with_digits(d, [&](auto n) {
    const DigP p = {x, q, e, rows, k};
    emu::run_grid((rows * (k / 32u) + 7u) / 8u, 256, 0, [&] { k_p1_digits<decltype(n)::value>(p); });
  });
}

void p1_emu_decode_b(uint32_t d, const uint8_t* q, const uint8_t* e, uint32_t rows, uint32_t k, float* out) {
  emu::shared_region(sm, kRegion);
  with_digits(d, [&](auto n) { emu::run_grid(rows / 8u, 32, 0, [&] { p1::k_decode_b<decltype(n)::value>(q, e, rows, k, out); }); });
}

SpkStatus p1_emu_pad(SpkRt* rt, uint32_t w, const void* in, void* out, uint32_t n_experts, uint32_t rows, uint32_t top_k) {
  emu::shared_region(pre, kRegion);
  PadP p;
  p.in = spk_groups_view(in, n_experts, rows, top_k);
  p.out = spk_groups_view(out, n_experts, rows, top_k);
  p.maxg = n_experts < rows * top_k ? n_experts : rows * top_k;
  return w == 32u ? launch_pad<32>(rt, p) : launch_pad<16>(rt, p);
}
}

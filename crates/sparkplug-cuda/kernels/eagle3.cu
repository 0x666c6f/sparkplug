/* ADR-013 §2. Exact FP32 accumulation order from forward.rs, independent of
 * window size. The ordinary K03/K04 reductions reassociate the dot product. */
#include "k03_linear.cuh"

namespace {

/* Stage the squares cooperatively, then sum them in column order. */
__global__ void k_tap(const uint16_t* x, uint16_t* slot, uint32_t d, float eps) {
  extern __shared__ float squares[];
  __shared__ float inv;
  spk_pdl_entry();
  x += (uint64_t)blockIdx.x * d;
  slot += (uint64_t)blockIdx.x * 3 * d;
  for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = bf16_to_f32(x[i]);
    squares[i] = __fmul_rn(v, v);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0;
    for (uint32_t i = 0; i < d; ++i) sum = __fadd_rn(sum, squares[i]);
    inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, (float)d), eps)));
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    slot[i] = f32_to_bf16(__fmul_rn(bf16_to_f32(x[i]), inv));
}

__device__ __forceinline__ void residual(const SpkLinearArgs& a, uint64_t i, float dot) {
  const float fin = bf16_to_f32(((const uint16_t*)a.add)[i]);
  ((uint16_t*)a.y)[i] = f32_to_bf16(__fadd_rn(round_bf16(dot), fin));
}

/* One thread per output element. A dense BF16 row has a single running sum. */
__global__ void k_fc_bf16(SpkLinearArgs a) {
  spk_pdl_entry();
  const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= a.w.n) return;
  const uint16_t* w = (const uint16_t*)a.w.dev + (uint64_t)n * a.w.k;
  const uint16_t* x = (const uint16_t*)a.x + (uint64_t)blockIdx.y * a.w.k;
  float acc = 0;
#pragma unroll 16
  for (uint32_t c = 0; c < a.w.k; ++c)
    acc = __fadd_rn(acc, __fmul_rn(bf16_to_f32(w[c]), bf16_to_f32(x[c])));
  residual(a, (uint64_t)blockIdx.y * a.w.n + n, acc);
}

/* GroupMatrix::matvec. A block reads a 16-row tile. Each thread computes one
 * 32-column dot at a time, then the first 16 threads sum scaled groups in order. */
template <int FMT>
__global__ void k_fc_group(SpkLinearArgs a) {
  extern __shared__ float parts[];
  spk_pdl_entry();
  const uint32_t r = threadIdx.x % 16, groups = a.w.k / 32;
  const uint8_t* tile = (const uint8_t*)a.w.dev + (uint64_t)blockIdx.x * a.w.stride_bytes;
  const uint16_t* x = (const uint16_t*)a.x + (uint64_t)blockIdx.y * a.w.k;
  for (uint32_t g = threadIdx.x / 16; g < groups; g += blockDim.x / 16) {
    GroupScale<FMT> scale;
    scale.load(tile, groups, g, r % 8);
    const float zp = r < 8 ? scale.z_lo : scale.z_hi;
    float acc = 0;
#pragma unroll
    for (uint32_t c = 0; c < 32; ++c) {
      // Inverse of layouts::{frag_row, frag_col} within each 16x16 half.
      const uint32_t lane = (r % 8) * 4 + (c % 8) / 2;
      const uint32_t e = (c % 2) + 2 * (r / 8) + 4 * ((c / 8) % 2);
      const uint32_t word = (2 * g + c / 16) * 32 + lane;
      float q;
      if constexpr (FMT == W_INT4)
        q = (float)((((const uint32_t*)tile)[word] >> (4 * e)) & 15u) - zp;
      else
        q = e4m3_value(tile[word * 8 + e]);
      acc = __fadd_rn(acc, __fmul_rn(q, bf16_to_f32(x[g * 32 + c])));
    }
    parts[g * 16 + r] = __fmul_rn(acc, r < 8 ? scale.s_lo : scale.s_hi);
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    float total = 0;
    for (uint32_t g = 0; g < groups; ++g) total = __fadd_rn(total, parts[g * 16 + r]);
    residual(a, (uint64_t)blockIdx.y * a.w.n + blockIdx.x * 16 + r, total);
  }
}

}  // namespace

extern "C" SpkStatus spk_k_eagle3_tap(SpkRt* rt, const SpkResidNormArgs* a) {
  SPK_ARGS(rt, a, "EAGLE-3 tap");
  SPK_REQUIRE(rt, a->ops == SPK_RN_TAP && a->plain_in && a->out_a && a->rows && a->d_model && a->d_model <= 8192,
              "EAGLE-3 tap: expected plain input and a slot of hcat");
  spk_launch(rt, k_tap, a->rows, 256, a->d_model * sizeof(float), (const uint16_t*)a->plain_in, (uint16_t*)a->out_a, a->d_model, a->eps);
  return spk_launched(rt, "K02 EAGLE-3 tap");
}

extern "C" SpkStatus spk_k_eagle3_fuse(SpkRt* rt, const SpkLinearArgs* a) {
  SPK_ARGS(rt, a, "EAGLE-3 fusion");
  const auto& w = a->w;
  SPK_REQUIRE(rt, a->epilogue == SPK_EPI_ADD_ROUNDED_BF16 && a->row_sel == SPK_ROWS_ALL && a->rows && a->rows <= 65535 &&
              w.dev && a->x && a->add && a->y && w.n && w.n <= 8192 && w.k == 3 * w.n, "EAGLE-3 fusion: expected [d, 3*d], hcat, fin and output");
  if (w.format == SPK_FMT_RAW_BF16) {
    SPK_REQUIRE(rt, w.bytes == 2ull * w.n * w.k, "EAGLE-3 fusion: invalid BF16 matrix");
    spk_launch(rt, k_fc_bf16, dim3((w.n + 31) / 32, a->rows), 32, 0, *a);
  } else {
    const bool int4 = w.format == SPK_FMT_INT4G32_T16;
    const uint32_t groups = w.k / 32;
    const uint64_t stride = spk_up(groups * (int4 ? 296u : 528u), 128);
    SPK_REQUIRE(rt, (int4 || w.format == SPK_FMT_MXFP8_T16) && w.n % 16 == 0 && w.k % 32 == 0 && ((uintptr_t)w.dev & 7u) == 0 &&
                w.stride_bytes == stride && w.bytes == w.n / 16 * stride, "EAGLE-3 fusion: invalid tiled matrix");
    spk_launch(rt, int4 ? k_fc_group<W_INT4> : k_fc_group<W_MXFP8>, dim3(w.n / 16, a->rows), 256, groups * 16 * sizeof(float), *a);
  }
  return spk_launched(rt, "K03 EAGLE-3 fusion");
}

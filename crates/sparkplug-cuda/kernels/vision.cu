/* vision.cu — the image encoder (sparkplug_vision.h; docs/P6_PIXTRAL_VISION_SPEC.md §3), one picture a pass.
 *
 * FP32 activations and BF16 weights. The encoder's values reach 3.6e5, which FP16 cannot hold, and BF16 between the
 * steps moves its result by 5e-2 to 1.5e-1 (§8.2 there), so nothing here rounds below FP32 and the tensor cores, which
 * take 16-bit operands, are not used. The products run on the FP32 units.
 *
 *   k_vis_unfold   the patches of a picture, and the 2 by 2 cells of the merger, as rows of a product
 *   k_vis_norm     RMSNorm
 *   k_vis_linear   every product with a weight, with what follows it: the residual add, RoPE, the gate, GELU
 *   k_vis_attend   attention of every patch over every patch, in tiles; no score outlives its tile
 *
 * The reference is sparkplug-core/src/reference/vision.rs. A product adds its terms in the reference's order, with a
 * fused multiply-add where the reference rounds the product first. */
#include "common.cuh"
#include "sparkplug_vision.h"

namespace {

/* ---- products ------------------------------------------------------------------------------- */

/* A block makes kRows rows by kLanes weight rows, 8 by 8 to a thread, and keeps the sums in registers for the whole of
 * k. Two buffers of kStep inputs take turns: one arrives while the other is used. 48 KiB together, so that two blocks
 * fit an SM. With GATE the lanes of a thread are four outputs of w, then the same four of w2. */
constexpr uint32_t kRows = 128, kLanes = 128, kStep = 32, kTile = 8;
constexpr uint32_t kLinearThreads = (kRows / kTile) * (kLanes / kTile);
struct LinearStage {
  float x[kRows][kStep];
  uint16_t w[kLanes][kStep];
};

template <int EPI>
__global__ void __launch_bounds__(kLinearThreads, 2) k_vis_linear(SpkVisLinearArgs a) {
  spk_pdl_entry();
  extern __shared__ __align__(16) unsigned char smem[];
  LinearStage* const stage = (LinearStage*)smem;
  constexpr bool kGate = EPI == SPK_VIS_GATE;
  constexpr uint32_t kOuts = kGate ? kLanes / 2 : kLanes, kOwn = kGate ? kTile / 2 : kTile;
  const uint32_t tid = threadIdx.x, r0 = blockIdx.y * kRows, n0 = blockIdx.x * kOuts;

  auto load = [&](uint32_t step) {
    LinearStage& s = stage[step & 1u];
    const uint32_t at = step * kStep;
    for (uint32_t i = tid; i < kRows * (kStep / 4u); i += kLinearThreads) {
      const uint32_t r = i / (kStep / 4u), c = i % (kStep / 4u) * 4u;
      const bool in = r0 + r < a.rows && at + c < a.k;
      cp_async16z(&s.x[r][c], in ? a.x + (uint64_t)(r0 + r) * a.k + at + c : a.x, in ? 16u : 0u);
    }
    for (uint32_t i = tid; i < kLanes * (kStep / 8u); i += kLinearThreads) {
      const uint32_t l = i / (kStep / 8u), c = i % (kStep / 8u) * 8u;
      const uint32_t o = n0 + (kGate ? l / kTile * kOwn + l % kOwn : l);
      const uint16_t* const w = (const uint16_t*)(kGate && l % kTile >= kOwn ? a.w2 : a.w);
      const bool in = o < a.n && at + c < a.k;
      cp_async16z(&s.w[l][c], in ? w + (uint64_t)o * a.k + at + c : w, in ? 16u : 0u);
    }
    cp_commit();
  };

  const uint32_t my_r = tid / (kLanes / kTile) * kTile, my_l = tid % (kLanes / kTile) * kTile;
  float sum[kTile][kTile];
#pragma unroll
  for (uint32_t r = 0; r < kTile; r++)
#pragma unroll
    for (uint32_t l = 0; l < kTile; l++) sum[r][l] = 0.0f;

  const uint32_t steps = (a.k + kStep - 1u) / kStep;
  load(0);
  for (uint32_t step = 0; step < steps; step++) {
    if (step + 1u < steps) {
      load(step + 1u);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const LinearStage& s = stage[step & 1u];
#pragma unroll 1
    for (uint32_t c = 0; c < kStep; c += 4u) {
      float4 x[kTile];
      uint2 w[kTile];
#pragma unroll
      for (uint32_t r = 0; r < kTile; r++) x[r] = *(const float4*)&s.x[my_r + r][c];
#pragma unroll
      for (uint32_t l = 0; l < kTile; l++) w[l] = *(const uint2*)&s.w[my_l + l][c];
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) {
        float wj[kTile];
#pragma unroll
        for (uint32_t l = 0; l < kTile; l++) {
          const uint32_t pair = j < 2u ? w[l].x : w[l].y;
          wj[l] = __uint_as_float(j % 2u ? pair & 0xFFFF0000u : pair << 16);
        }
#pragma unroll
        for (uint32_t r = 0; r < kTile; r++) {
          const float xj = j == 0u ? x[r].x : j == 1u ? x[r].y : j == 2u ? x[r].z : x[r].w;
#pragma unroll
          for (uint32_t l = 0; l < kTile; l++) sum[r][l] = __fmaf_rn(xj, wj[l], sum[r][l]);
        }
      }
    }
    __syncthreads();
  }

  const uint32_t n = n0 + (kGate ? my_l / 2u : my_l);
#pragma unroll
  for (uint32_t r = 0; r < kTile; r++) {
    const uint32_t row = r0 + my_r + r;
    if (row >= a.rows) break;
    float* const y = a.y + (uint64_t)row * a.n + n;
    if constexpr (EPI == SPK_VIS_ROPE) {
#pragma unroll
      for (uint32_t l = 0; l < kTile; l += 2u) {
        if (n + l >= a.n) break;
        /* The first half of a head's pairs turns with the patch's row, the second with its column (rope_2d_angle). */
        const uint32_t half = a.head_dim / 2u, pair = (n + l) % a.head_dim / 2u;
        const uint32_t position = pair < (half + 1u) / 2u ? row / a.cols : row % a.cols;
        const float2 t = ((const float2*)a.rope)[(uint64_t)position * half + pair]; /* cos, sin */
        y[l] = sum[r][l] * t.x - sum[r][l + 1u] * t.y;
        y[l + 1u] = sum[r][l] * t.y + sum[r][l + 1u] * t.x;
      }
    } else {
#pragma unroll
      for (uint32_t l = 0; l < kOwn; l++) {
        if (n + l >= a.n) break;
        const float v = sum[r][l];
        if constexpr (EPI == SPK_VIS_ADD) {
          y[l] += v;
        } else if constexpr (EPI == SPK_VIS_GATE) {
          y[l] = v / (1.0f + expf(-v)) * sum[r][l + kOwn];
        } else if constexpr (EPI == SPK_VIS_GELU_TANH) {
          y[l] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        } else if constexpr (EPI == SPK_VIS_GELU_ERF) {
          y[l] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
        } else {
          y[l] = v;
        }
      }
    }
  }
}

/* ---- RMSNorm -------------------------------------------------------------------------------- */

constexpr uint32_t kNormThreads = 256;

/* One block a row. The squares are added per thread, then per warp in pairs, then warp by warp. */
__global__ void __launch_bounds__(kNormThreads) k_vis_norm(SpkVisNormArgs a) {
  spk_pdl_entry();
  __shared__ float part[kNormThreads / 32u];
  __shared__ float scale;
  const float* const x = a.x + (uint64_t)blockIdx.x * a.d;
  float* const y = a.y + (uint64_t)blockIdx.x * a.d;
  const uint16_t* const weight = (const uint16_t*)a.weight;
  float s = 0.0f;
  for (uint32_t i = threadIdx.x; i < a.d; i += kNormThreads) s = __fmaf_rn(x[i], x[i], s);
#pragma unroll
  for (uint32_t d = 16; d; d /= 2u) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
  if (threadIdx.x % 32u == 0u) part[threadIdx.x / 32u] = s;
  __syncthreads();
  if (threadIdx.x == 0u) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNormThreads / 32u; w++) sum += part[w];
    scale = 1.0f / sqrtf(sum / (float)a.d + a.eps);
  }
  __syncthreads();
  const float by = scale;
  for (uint32_t i = threadIdx.x; i < a.d; i += kNormThreads) y[i] = x[i] * by * bf16_to_f32(__ldg(weight + i));
}

/* ---- attention ------------------------------------------------------------------------------ */

/* A block is kQ queries of one head over all keys, kC of them at a time: k arrives while v is used and v while k is.
 * The softmax runs with the largest score so far: where a tile has a larger one, the sums made before are scaled down to
 * it. 49,024 bytes, so that two blocks fit an SM. */
constexpr uint32_t kQ = 32, kC = 28, kH = 128, kAttendThreads = 64;
struct AttendStage {
  float q[kQ][kH], k[kC][kH], v[kC][kH];
  float p[kC][kQ];              /* scores, then exp(score - top) */
  float top[kQ], total[kQ], fade[kQ];
};
static_assert(sizeof(AttendStage) == 49024, "the shared memory of an attention block");

__global__ void __launch_bounds__(kAttendThreads, 2) k_vis_attend(SpkVisAttendArgs a) {
  spk_pdl_entry();
  extern __shared__ __align__(16) unsigned char smem[];
  AttendStage& s = *(AttendStage*)smem;
  const uint32_t tid = threadIdx.x, d = a.heads * a.head_dim, h0 = blockIdx.y * a.head_dim, q0 = blockIdx.x * kQ;

  /* `count` rows of a head from row `at` on; rows behind the last and dimensions behind head_dim are zero. */
  auto load = [&](float (*to)[kH], const float* from, uint32_t at, uint32_t count) {
    for (uint32_t i = tid; i < count * (kH / 4u); i += kAttendThreads) {
      const uint32_t r = i / (kH / 4u), c = i % (kH / 4u) * 4u;
      const bool in = at + r < a.rows && c < a.head_dim;
      cp_async16z(&to[r][c], in ? from + (uint64_t)(at + r) * d + h0 + c : from, in ? 16u : 0u);
    }
  };

  /* Scores: 4 queries by 4 keys to a thread, 7 of 8 threads. Sums: 8 queries by 8 dimensions. */
  const uint32_t sq = tid / 8u * 4u, sk = tid % 8u * 4u;
  const uint32_t oq = tid / 16u * 8u, od = tid % 16u * 8u;
  float out[8][8];
#pragma unroll
  for (uint32_t i = 0; i < 8u; i++)
#pragma unroll
    for (uint32_t j = 0; j < 8u; j++) out[i][j] = 0.0f;
  if (tid < kQ) {
    s.top[tid] = -INFINITY;
    s.total[tid] = 0.0f;
  }

  load(s.q, a.q, q0, kQ);
  load(s.k, a.k, 0, kC);
  cp_commit();
  for (uint32_t k0 = 0; k0 < a.rows; k0 += kC) {
    load(s.v, a.v, k0, kC);
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    if (sk < kC) {
      float dot[4][4];
#pragma unroll
      for (uint32_t i = 0; i < 4u; i++)
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) dot[i][j] = 0.0f;
#pragma unroll 1
      for (uint32_t c = 0; c < a.head_dim; c += 4u) {
        float4 q[4], k[4];
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
          q[i] = *(const float4*)&s.q[sq + i][c];
          k[i] = *(const float4*)&s.k[sk + i][c];
        }
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++)
#pragma unroll
          for (uint32_t j = 0; j < 4u; j++) {
            float t = dot[i][j];
            t = __fmaf_rn(q[i].x, k[j].x, t);
            t = __fmaf_rn(q[i].y, k[j].y, t);
            t = __fmaf_rn(q[i].z, k[j].z, t);
            dot[i][j] = __fmaf_rn(q[i].w, k[j].w, t);
          }
      }
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) {
        const bool in = k0 + sk + j < a.rows;
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) s.p[sk + j][sq + i] = in ? dot[i][j] * a.scale : -INFINITY;
      }
    }
    __syncthreads();

    /* Nobody reads the keys any more. */
    if (k0 + kC < a.rows) load(s.k, a.k, k0 + kC, kC);
    cp_commit();
    if (tid < kQ) {
      const float before = s.top[tid];
      float top = before;
      for (uint32_t j = 0; j < kC; j++) top = fmaxf(top, s.p[j][tid]);
      const float fade = expf(before - top);
      float total = s.total[tid] * fade;
      for (uint32_t j = 0; j < kC; j++) {
        const float e = expf(s.p[j][tid] - top);
        s.p[j][tid] = e;
        total += e;
      }
      s.top[tid] = top;
      s.fade[tid] = fade;
      s.total[tid] = total;
    }
    cp_wait<1>();
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
      const float fade = s.fade[oq + i];
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) out[i][j] *= fade;
    }
#pragma unroll 1
    for (uint32_t r = 0; r < kC; r++) {
      float4 p[2], v[2];
#pragma unroll
      for (uint32_t i = 0; i < 2u; i++) {
        p[i] = *(const float4*)&s.p[r][oq + 4u * i];
        v[i] = *(const float4*)&s.v[r][od + 4u * i];
      }
      const float pr[8] = {p[0].x, p[0].y, p[0].z, p[0].w, p[1].x, p[1].y, p[1].z, p[1].w};
      const float vr[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
      for (uint32_t i = 0; i < 8u; i++)
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) out[i][j] = __fmaf_rn(pr[i], vr[j], out[i][j]);
    }
    __syncthreads();
  }

  if (od >= a.head_dim) return;
#pragma unroll
  for (uint32_t i = 0; i < 8u; i++) {
    const uint32_t row = q0 + oq + i;
    if (row >= a.rows) break;
    const float total = s.total[oq + i];
    float* const y = a.out + (uint64_t)row * d + h0 + od;
#pragma unroll
    for (uint32_t j = 0; j < 8u; j++) y[j] = out[i][j] / total;
  }
}

/* ---- gathering ------------------------------------------------------------------------------ */

constexpr uint32_t kUnfoldThreads = 256;

__global__ void __launch_bounds__(kUnfoldThreads) k_vis_unfold(SpkVisUnfoldArgs a) {
  spk_pdl_entry();
  const uint64_t i = (uint64_t)blockIdx.x * kUnfoldThreads + threadIdx.x;
  if (i >= (uint64_t)a.rows * a.cols * a.stride) return;
  const uint32_t cell = (uint32_t)(i / a.stride), at = (uint32_t)(i % a.stride);
  const uint32_t c = at / (a.side * a.side), dr = at / a.side % a.side, dc = at % a.side;
  float v = 0.0f;
  if (c < a.channels) {
    const uint32_t width = a.cols * a.side;
    const uint32_t row = cell / a.cols * a.side + dr, col = cell % a.cols * a.side + dc;
    v = a.interleaved ? a.x[((uint64_t)row * width + col) * a.channels + c] : a.x[((uint64_t)c * a.rows * a.side + row) * width + col];
  }
  a.y[i] = v;
}

/* Whether an address may be copied from 16 bytes at a time. */
bool aligned16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

}  // namespace

extern "C" SpkStatus spk_v_linear(SpkRt* rt, const SpkVisLinearArgs* a) {
  SPK_ARGS(rt, a, "vision product");
  const uint32_t epi = a->epilogue;
  SPK_REQUIRE(rt, a->w && a->x && a->y && a->rows && a->n && a->k && a->k % 8 == 0 && a->n <= 1u << 20 && a->k <= 1u << 20,
              "vision product: a weight [%u, %u] over %u rows, or a buffer that is not there", a->n, a->k, a->rows);
  SPK_REQUIRE(rt, aligned16(a->w) && aligned16(a->x) && aligned16(a->w2), "vision product: inputs off a 16-byte boundary");
  SPK_REQUIRE(rt, epi != SPK_VIS_GATE || a->w2, "vision product: a gate without its second weight");
  SPK_REQUIRE(rt, epi != SPK_VIS_ROPE || (a->rope && a->head_dim && a->head_dim % 8 == 0 && a->n % a->head_dim == 0 && a->cols &&
                                          a->cols <= a->positions && (a->rows - 1) / a->cols < a->positions),
              "vision product: RoPE over %u rows of %u patches, heads of %u and %u positions", a->rows, a->cols, a->head_dim, a->positions);
  const uint32_t outs = epi == SPK_VIS_GATE ? kLanes / 2 : kLanes;
  const dim3 grid((a->n + outs - 1) / outs, (a->rows - 1) / kRows + 1);
  SPK_REQUIRE(rt, grid.y <= 65535, "vision product: %u rows", a->rows);
  const size_t smem = 2 * sizeof(LinearStage);
  switch (epi) {
    case SPK_VIS_NONE: spk_launch(rt, k_vis_linear<SPK_VIS_NONE>, grid, kLinearThreads, smem, *a); break;
    case SPK_VIS_ADD: spk_launch(rt, k_vis_linear<SPK_VIS_ADD>, grid, kLinearThreads, smem, *a); break;
    case SPK_VIS_ROPE: spk_launch(rt, k_vis_linear<SPK_VIS_ROPE>, grid, kLinearThreads, smem, *a); break;
    case SPK_VIS_GATE: spk_launch(rt, k_vis_linear<SPK_VIS_GATE>, grid, kLinearThreads, smem, *a); break;
    case SPK_VIS_GELU_TANH: spk_launch(rt, k_vis_linear<SPK_VIS_GELU_TANH>, grid, kLinearThreads, smem, *a); break;
    case SPK_VIS_GELU_ERF: spk_launch(rt, k_vis_linear<SPK_VIS_GELU_ERF>, grid, kLinearThreads, smem, *a); break;
    default: return spk_fail(rt, SPK_E_INVALID, "vision product: unknown epilogue %u", epi);
  }
  return spk_launched(rt, "vision product");
}

extern "C" SpkStatus spk_v_norm(SpkRt* rt, const SpkVisNormArgs* a) {
  SPK_ARGS(rt, a, "vision norm");
  SPK_REQUIRE(rt, a->weight && a->x && a->y && a->rows && a->rows <= 0x7FFFFFFFu && a->d && a->d <= 1u << 20, "vision norm: %u rows of %u", a->rows, a->d);
  spk_launch(rt, k_vis_norm, a->rows, kNormThreads, 0, *a);
  return spk_launched(rt, "vision norm");
}

extern "C" SpkStatus spk_v_attend(SpkRt* rt, const SpkVisAttendArgs* a) {
  SPK_ARGS(rt, a, "vision attention");
  SPK_REQUIRE(rt, a->q && a->k && a->v && a->out && a->rows && a->rows <= 1u << 20 && a->heads && a->heads <= 65535,
              "vision attention: %u rows, %u heads, or a buffer that is not there", a->rows, a->heads);
  SPK_REQUIRE(rt, a->head_dim && a->head_dim % 8 == 0 && a->head_dim <= kH, "vision attention: heads of %u", a->head_dim);
  SPK_REQUIRE(rt, aligned16(a->q) && aligned16(a->k) && aligned16(a->v), "vision attention: rows off a 16-byte boundary");
  SPK_REQUIRE(rt, a->out != a->q && a->out != a->k && a->out != a->v, "vision attention: its result takes the place of an input");
  /* The blocks of one head follow each other: they read the same keys and values, which L2 then has. */
  spk_launch(rt, k_vis_attend, dim3((a->rows - 1) / kQ + 1, a->heads), kAttendThreads, sizeof(AttendStage), *a);
  return spk_launched(rt, "vision attention");
}

extern "C" SpkStatus spk_v_unfold(SpkRt* rt, const SpkVisUnfoldArgs* a) {
  SPK_ARGS(rt, a, "vision unfold");
  SPK_REQUIRE(rt, a->x && a->y && a->x != a->y && a->rows && a->cols && a->side && a->channels, "vision unfold: nothing to gather");
  SPK_REQUIRE(rt, a->rows <= 4096 && a->cols <= 4096 && a->side <= 64 && a->channels <= 1u << 16 &&
                  a->stride >= a->channels * a->side * a->side && a->stride <= 1u << 20,
              "vision unfold: %u by %u cells of %u, %u channels, rows of %u", a->rows, a->cols, a->side, a->channels, a->stride);
  const uint64_t blocks = ((uint64_t)a->rows * a->cols * a->stride + kUnfoldThreads - 1) / kUnfoldThreads;
  SPK_REQUIRE(rt, blocks <= 0x7FFFFFFFu, "vision unfold: %llu blocks", (unsigned long long)blocks);
  spk_launch(rt, k_vis_unfold, dim3((uint32_t)blocks), kUnfoldThreads, 0, *a);
  return spk_launched(rt, "vision unfold");
}

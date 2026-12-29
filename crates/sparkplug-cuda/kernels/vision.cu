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
 * fit an SM. With GATE the lanes of a thread are four outputs of w, then the same four of w2.
 *
 * What the threads of a warp read with one instruction lies side by side: the thread's tile is the third index, not the
 * first. With whole rows one behind the other, 16 threads read addresses 512 bytes apart, all in one bank of the shared
 * memory, and the product takes twice as long. */
constexpr uint32_t kRows = 128, kLanes = 128, kStep = 32, kTile = 8;
constexpr uint32_t kLinearThreads = (kRows / kTile) * (kLanes / kTile);
struct LinearStage {
  float x[kStep / 4u][kTile][kRows / kTile][4];
  uint16_t w[kStep / 8u][kTile][kLanes / kTile][8];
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
      cp_async16z(s.x[c / 4u][r % kTile][r / kTile], in ? a.x + (uint64_t)(r0 + r) * a.k + at + c : a.x, in ? 16u : 0u);
    }
    for (uint32_t i = tid; i < kLanes * (kStep / 8u); i += kLinearThreads) {
      const uint32_t l = i / (kStep / 8u), c = i % (kStep / 8u) * 8u;
      const uint32_t o = n0 + (kGate ? l / kTile * kOwn + l % kOwn : l);
      const uint16_t* const w = (const uint16_t*)(kGate && l % kTile >= kOwn ? a.w2 : a.w);
      const bool in = o < a.n && at + c < a.k;
      cp_async16z(s.w[c / 8u][l % kTile][l / kTile], in ? w + (uint64_t)o * a.k + at + c : w, in ? 16u : 0u);
    }
    cp_commit();
  };

  const uint32_t tile_r = tid / (kLanes / kTile), tile_l = tid % (kLanes / kTile), my_r = tile_r * kTile, my_l = tile_l * kTile;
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
      for (uint32_t r = 0; r < kTile; r++) x[r] = *(const float4*)s.x[c / 4u][r][tile_r];
#pragma unroll
      for (uint32_t l = 0; l < kTile; l++) w[l] = *(const uint2*)&s.w[c / 8u][l][tile_l][c % 8u];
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

/* A block is kQ queries of one head over all keys, kC keys at a time, 256 threads (32 query groups of 4 queries by 8
 * lanes). The block's queries stay resident in shared memory from the first key tile to the last so Q is read once
 * instead of once per key tile. Every thread scores 4 queries by 8 keys across kD dimensions at a time, runs the online
 * softmax in registers across its 8-lane warp group, broadcasts the tile's exponentials with warp shuffles (no P buffer
 * in shared memory), and accumulates 4 queries by 16 value dimensions over kR keys at a time in the exact baseline
 * reduction order. */
constexpr uint32_t kQ = 128, kC = 64, kH = 128, kD = 32, kR = 16, kAttendThreads = 256;
constexpr uint32_t kScoreSteps = kH / kD, kVSteps = kC / kR;
constexpr uint32_t kCTiles = kC / 8u, kQGroups = kAttendThreads / kCTiles, kThreadQ = kQ / kQGroups;
struct AttendStage {
  float q[kH / 4u][kThreadQ][kQGroups][4];
  union Buffer {
    float k[kD / 4u][8][kCTiles][4];
    float v[kR][4][8][4];
  } buffer[2];
};
static_assert(sizeof(AttendStage) == 81920, "the shared memory of an attention block");

__global__ void __launch_bounds__(kAttendThreads, 1) k_vis_attend(SpkVisAttendArgs a) {
  spk_pdl_entry();
  extern __shared__ __align__(16) unsigned char smem[];
  AttendStage& s = *(AttendStage*)smem;
  const uint32_t tid = threadIdx.x, d = a.heads * a.head_dim, h0 = blockIdx.y * a.head_dim, q0 = blockIdx.x * kQ;

  /* Four dimensions of row `r` from `c` on; zeros for a row behind the last and for a dimension behind head_dim. */
  auto copy = [&](float* to, const float* from, uint32_t r, uint32_t c) {
    const bool in = r < a.rows && c < a.head_dim;
    cp_async16z(to, in ? from + (uint64_t)r * d + h0 + c : from, in ? 16u : 0u);
  };
  auto load_q = [&]() {
    for (uint32_t i = tid; i < kQ * (kH / 4u); i += kAttendThreads) {
      const uint32_t r = i / (kH / 4u), c = i % (kH / 4u);
      copy(s.q[c][r % kThreadQ][r / kThreadQ], a.q, q0 + r, c * 4u);
    }
    cp_commit();
  };
  auto load_k = [&](uint32_t step, uint32_t k0) {
    AttendStage::Buffer& b = s.buffer[step & 1u];
    for (uint32_t i = tid; i < kC * (kD / 4u); i += kAttendThreads) {
      const uint32_t r = i / (kD / 4u), c = i % (kD / 4u);
      copy(b.k[c][r % 8u][r / 8u], a.k, k0 + r, step * kD + c * 4u);
    }
    cp_commit();
  };
  auto load_v = [&](uint32_t vstep, uint32_t k0) {
    AttendStage::Buffer& b = s.buffer[vstep & 1u];
    for (uint32_t i = tid; i < kR * (kH / 4u); i += kAttendThreads) {
      const uint32_t r = i / (kH / 4u), c = i % (kH / 4u);
      copy(b.v[r][c % 4u][c / 4u], a.v, k0 + vstep * kR + r, c * 4u);
    }
    cp_commit();
  };

  const uint32_t score_q = tid / kCTiles, score_k = tid % kCTiles;
  const uint32_t lane_base = (tid & 31u) & ~7u;
  float out[kThreadQ][16];
  float top_reg[kThreadQ];
  float total_reg[kThreadQ];
#pragma unroll
  for (uint32_t i = 0; i < kThreadQ; i++) {
    top_reg[i] = -INFINITY;
    total_reg[i] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; j++) out[i][j] = 0.0f;
  }

  load_q();
  load_k(0, 0);
  cp_wait<1>();
  __syncthreads();

  for (uint32_t k0 = 0; k0 < a.rows; k0 += kC) {
    float dot[kThreadQ][8];
#pragma unroll
    for (uint32_t i = 0; i < kThreadQ; i++)
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) dot[i][j] = 0.0f;

#pragma unroll 1
    for (uint32_t step = 0; step < kScoreSteps; step++) {
      if (step + 1u < kScoreSteps) {
        load_k(step + 1u, k0);
      } else {
        load_v(0, k0);
      }
      cp_wait<1>();
      __syncthreads();
      const AttendStage::Buffer& b = s.buffer[step & 1u];
      const uint32_t c_base = step * (kD / 4u);
#pragma unroll 1
      for (uint32_t c = 0; c < kD / 4u; c++) {
        float4 q[kThreadQ];
#pragma unroll
        for (uint32_t i = 0; i < kThreadQ; i++) q[i] = *(const float4*)s.q[c_base + c][i][score_q];
#pragma unroll
        for (uint32_t kh = 0; kh < 2u; kh++) {
          float4 k[4];
#pragma unroll
          for (uint32_t j = 0; j < 4u; j++) k[j] = *(const float4*)b.k[c][kh * 4u + j][score_k];
#pragma unroll
          for (uint32_t i = 0; i < kThreadQ; i++)
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) {
              float t = dot[i][kh * 4u + j];
              t = __fmaf_rn(q[i].x, k[j].x, t);
              t = __fmaf_rn(q[i].y, k[j].y, t);
              t = __fmaf_rn(q[i].z, k[j].z, t);
              dot[i][kh * 4u + j] = __fmaf_rn(q[i].w, k[j].w, t);
            }
        }
      }
      __syncthreads();
    }

    /* The eight threads that share four queries are neighbours in a warp. */
#pragma unroll
    for (uint32_t i = 0; i < kThreadQ; i++) {
      float top = -INFINITY;
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) {
        dot[i][j] = k0 + score_k * 8u + j < a.rows ? dot[i][j] * a.scale : -INFINITY;
        top = fmaxf(top, dot[i][j]);
      }
#pragma unroll
      for (uint32_t x = 1; x < kCTiles; x *= 2u) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, x));
      const float before = top_reg[i];
      top = fmaxf(top, before);
      float sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) {
        dot[i][j] = expf(dot[i][j] - top);
        sum += dot[i][j];
      }
#pragma unroll
      for (uint32_t x = 1; x < kCTiles; x *= 2u) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, x);
      const float fade = expf(before - top);
      total_reg[i] = total_reg[i] * fade + sum;
      top_reg[i] = top;
#pragma unroll
      for (uint32_t j = 0; j < 16u; j++) out[i][j] *= fade;
    }

#pragma unroll 1
    for (uint32_t vstep = 0; vstep < kVSteps; vstep++) {
      if (vstep + 1u < kVSteps) {
        load_v(vstep + 1u, k0);
        cp_wait<1>();
      } else if (k0 + kC < a.rows) {
        load_k(0, k0 + kC);
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();
      const AttendStage::Buffer& b = s.buffer[vstep & 1u];
      constexpr uint32_t kLanesPerV = kR / 8u;
      const uint32_t base_lane = vstep * kLanesPerV;
#pragma unroll 1
      for (uint32_t dl = 0; dl < kLanesPerV; dl++) {
        const uint32_t src_lane = lane_base + base_lane + dl;
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) {
          const uint32_t r = dl * 8u + j;
          float pr[kThreadQ];
#pragma unroll
          for (uint32_t i = 0; i < kThreadQ; i++) pr[i] = __shfl_sync(0xFFFFFFFFu, dot[i][j], src_lane);
          const float4 v0 = *(const float4*)b.v[r][0][score_k];
          const float4 v1 = *(const float4*)b.v[r][1][score_k];
          const float4 v2 = *(const float4*)b.v[r][2][score_k];
          const float4 v3 = *(const float4*)b.v[r][3][score_k];
#pragma unroll
          for (uint32_t i = 0; i < kThreadQ; i++) {
            out[i][0] = __fmaf_rn(pr[i], v0.x, out[i][0]);
            out[i][1] = __fmaf_rn(pr[i], v0.y, out[i][1]);
            out[i][2] = __fmaf_rn(pr[i], v0.z, out[i][2]);
            out[i][3] = __fmaf_rn(pr[i], v0.w, out[i][3]);
            out[i][4] = __fmaf_rn(pr[i], v1.x, out[i][4]);
            out[i][5] = __fmaf_rn(pr[i], v1.y, out[i][5]);
            out[i][6] = __fmaf_rn(pr[i], v1.z, out[i][6]);
            out[i][7] = __fmaf_rn(pr[i], v1.w, out[i][7]);
            out[i][8] = __fmaf_rn(pr[i], v2.x, out[i][8]);
            out[i][9] = __fmaf_rn(pr[i], v2.y, out[i][9]);
            out[i][10] = __fmaf_rn(pr[i], v2.z, out[i][10]);
            out[i][11] = __fmaf_rn(pr[i], v2.w, out[i][11]);
            out[i][12] = __fmaf_rn(pr[i], v3.x, out[i][12]);
            out[i][13] = __fmaf_rn(pr[i], v3.y, out[i][13]);
            out[i][14] = __fmaf_rn(pr[i], v3.z, out[i][14]);
            out[i][15] = __fmaf_rn(pr[i], v3.w, out[i][15]);
          }
        }
      }
      __syncthreads();
    }
  }

  const uint32_t h_base = score_k * 16u;
  if (h_base >= a.head_dim) return;
  const bool full16 = (a.head_dim - h_base) >= 16u;
#pragma unroll
  for (uint32_t i = 0; i < kThreadQ; i++) {
    const uint32_t row = q0 + score_q * kThreadQ + i;
    if (row >= a.rows) break;
    const float total = total_reg[i];
    float* const y = a.out + (uint64_t)row * d + h0 + h_base;
    if (full16) {
#pragma unroll
      for (uint32_t j = 0; j < 16u; j++) y[j] = out[i][j] / total;
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 8u; j++) y[j] = out[i][j] / total;
    }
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
  SPK_CUDA(rt, cudaFuncSetAttribute(k_vis_attend, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttendStage)));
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

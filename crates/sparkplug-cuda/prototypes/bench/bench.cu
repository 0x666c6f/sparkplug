/* bench.cu — the prototypes on the device. ../build.sh makes it, ../run_gpu.sh runs it, ../README.md says what to
 * run and what to expect.
 *
 *   proto_bench rate [--warps 8|16|24]  what the tensor core does a nanosecond, by operand format
 *   proto_bench check                   the FP4 and FP8 instructions against what the host expects of them
 *   proto_bench experts [options]       P1 against production K08 on one layer's experts
 *       --rows N (5960) --experts N (512) --digits D (4; 0: one to four) --profile P (all) --passes N (5) --alone
 *       --top N (10) --keep PERCENT (83)  slots a row, and how many of them pruning leaves
 *       --slice FILE                      real MXFP4 records (splug_slice.py) instead of random ones, and the
 *                                         first rows against FP64
 *   proto_bench linear [options]        the FP8 GEMM of ../p1_mxf8 against production K04, random weights, each
 *                                       matrix in the format the artifact stores (INT4 as INT4: no copy)
 *       --rows N (5960) --shape NAME (all) --profile P (the four cuts) --passes N (7) --dist D (gauss) --warm
 *       --copy                            beside it, an INT4 matrix as an MXFP8_T16 copy (what Stage 1 timed)
 *   proto_bench accuracy --slice FILE   the same on real weights, against FP64 [--rows N (432) --dist D]
 *   proto_bench small [--rows N (1)]    the K03 sketches against production K03, a [512 × 3072] MXFP8 matrix
 *   proto_bench ramp                    whether a pause of the host slows the device's next launch
 *
 * Activations are synthetic. Weights are random unless --slice names a file that splug_slice.py cut from an
 * artifact; nothing else is read from disk, and nothing is written. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../k03_small_m/k03_small_m.h"
#include "../p1_mxf4/p1_experts.cu" /* its kernels are in an anonymous namespace; `check` launches one of them */
#include "../p1_mxf4/probe.cuh"
#include "../p1_mxf8/mxf8.cuh"
#include "../p1_mxf8/p1_linear.h"

namespace {

/* ---- host helpers ---------------------------------------------------------------------------------- */

SpkRt* rt;

void ok(SpkStatus s) {
  if (s == SPK_OK) return;
  fprintf(stderr, "status %d: %s\n", (int)s, spk_rt_last_error(rt));
  exit(1);
}
std::vector<void*> held;
template <class T = void>
T* device(uint64_t bytes) {
  void *host = nullptr, *dev = nullptr;
  ok(spk_rt_alloc(rt, bytes, SPK_MEM_SCRATCH, &host, &dev));
  held.push_back(dev);
  return (T*)dev;
}
/* Frees what `device` has handed out. */
void release() {
  ok(spk_rt_sync(rt));
  for (void* d : held) ok(spk_rt_free(rt, d, SPK_MEM_SCRATCH));
  held.clear();
}
template <class T>
T* upload(const std::vector<T>& v) {
  T* d = device<T>(v.size() * sizeof(T));
  ok(spk_rt_copy(rt, d, v.data(), v.size() * sizeof(T)));
  ok(spk_rt_sync(rt));
  return d;
}
template <class T>
std::vector<T> download(const void* d, size_t n) {
  std::vector<T> v(n);
  ok(spk_rt_copy(rt, v.data(), d, n * sizeof(T)));
  ok(spk_rt_sync(rt));
  return v;
}
uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
double fastest, slowest; /* of the passes last timed */
double median(std::vector<double>& t) {
  std::sort(t.begin(), t.end());
  fastest = t.front(), slowest = t.back();
  return t[t.size() / 2];
}
/* Milliseconds of `f` from an idle device to an idle device: the median of `passes`, after one more. */
template <class F>
double time_ms(int passes, F&& f) {
  std::vector<double> t;
  for (int i = 0; i <= passes; i++) {
    ok(spk_rt_sync(rt));
    const auto t0 = std::chrono::steady_clock::now();
    f();
    ok(spk_rt_sync(rt));
    if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return median(t);
}
/* f(0) … f(n − 1) on up to eight threads of the host. */
template <class F>
void par_for(uint32_t n, F&& f) {
  const uint32_t nt = std::max(1u, std::min({8u, std::thread::hardware_concurrency(), n}));
  std::vector<std::thread> th;
  for (uint32_t t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t i = t; i < n; i += nt) f(i);
    });
  for (std::thread& t : th) t.join();
}
double rel(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); i++) d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), n += (double)b[i] * b[i];
  return sqrt(d / n);
}
/* Conversions on the host: those of common.cuh are the device's. */
uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
float of_bf16(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
uint16_t to_bf16(float f) { /* finite values, to nearest even */
  const uint32_t u = bits(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float of_f16(uint16_t u) {
  __half h;
  memcpy(&h, &u, 2);
  return __half2float(h);
}
uint16_t to_f16(float f) {
  const __half h = __float2half_rn(f);
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}
std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> r(v.size());
  for (size_t i = 0; i < v.size(); i++) r[i] = of_bf16(v[i]);
  return r;
}

/* ---- rate -------------------------------------------------------------------------------------------- */

enum { F16_K16, BF16_K16, E4M3_K32, MXF8_K32, MXF4_K64, U8S8_K32, U4S4_K64 };
template <int KIND>
using Sum = std::conditional_t<(KIND >= U8S8_K32), int, float>;

template <int KIND>
__device__ __forceinline__ void one_mma(Sum<KIND> c[4], const uint32_t a[4], const uint32_t b[2], uint32_t s) {
#define P1_MMA(what, reg)                                                                          \
  asm volatile("mma.sync.aligned." what " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
               : reg(c[0]), reg(c[1]), reg(c[2]), reg(c[3])                                        \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
  if constexpr (KIND == F16_K16) P1_MMA("m16n8k16.row.col.f32.f16.f16.f32", "+f");
  if constexpr (KIND == BF16_K16) P1_MMA("m16n8k16.row.col.f32.bf16.bf16.f32", "+f");
  if constexpr (KIND == E4M3_K32) P1_MMA("m16n8k32.row.col.f32.e4m3.e4m3.f32", "+f");
  if constexpr (KIND == MXF8_K32) p8::mma_mxf8(c, a, b[0], b[1], s, s);
  if constexpr (KIND == MXF4_K64) p1::mma_mxf4<0>(c, a, b, s, s);
  if constexpr (KIND == U8S8_K32) P1_MMA("m16n8k32.row.col.s32.u8.s8.s32", "+r");
  if constexpr (KIND == U4S4_K64) P1_MMA("m16n8k64.row.col.s32.u4.s4.s32", "+r");
#undef P1_MMA
}

constexpr uint32_t kRateRound = 16;

/* WARPS warps an SM, each `rounds` times 16 instructions over four independent sums, operands in registers. */
template <int KIND, uint32_t WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1) k_rate(uint32_t rounds, const uint32_t* in, float* out) {
  uint32_t a[4], b[2];
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) a[i] = in[i];
  b[0] = in[4], b[1] = in[5];
  const uint32_t s = in[6];
  Sum<KIND> c[4][4] = {};
  for (uint32_t r = 0; r < rounds; r++) {
#pragma unroll
    for (uint32_t u = 0; u < kRateRound; u++) one_mma<KIND>(c[u % 4u], a, b, s);
  }
  Sum<KIND> sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < 16u; i++) sum += c[i / 4u][i % 4u];
  out[blockIdx.x * blockDim.x + threadIdx.x] = (float)sum;
}

uint32_t rate_warps = 24;

/* The same with B, and for 16 bytes the scale too, from shared memory before every instruction, as a GEMM has them:
 * BYTES 8 or 16 in one load a lane. FMA: after that many instructions, the four multiply-adds a group's scales take
 * (2: K04; 1: the FP8 GEMM over INT4 codes, whose scale the instruction cannot apply); 0: none. */
template <int KIND, uint32_t WARPS, uint32_t BYTES, uint32_t FMA>
__global__ void __launch_bounds__(WARPS * 32, 1) k_rate_loads(uint32_t rounds, const uint32_t* in, float* out) {
  __shared__ uint4 sm[64 * 32];
  for (uint32_t i = threadIdx.x; i < 64u * 32u; i += blockDim.x) sm[i] = make_uint4(in[4], in[5], in[6], 0);
  __syncthreads();
  uint32_t a[4];
#pragma unroll
  for (uint32_t i = 0; i < 4u; i++) a[i] = in[i];
  const uint32_t lane = threadIdx.x & 31u;
  const float scale = __uint_as_float(in[7]);
  Sum<KIND> c[4][4] = {};
  float tot[4][4] = {};
  for (uint32_t r = 0; r < rounds; r++) {
#pragma unroll
    for (uint32_t u = 0; u < kRateRound; u++) {
      const uint4* at = sm + ((r + u * 5u) & 63u) * 32u + lane;
      uint32_t b[2], s = p1::kUnit;
      if constexpr (BYTES == 16u) {
        const uint4 v = *at;
        b[0] = v.x, b[1] = v.y, s = v.z;
      } else {
        const uint2 v = *(const uint2*)at;
        b[0] = v.x, b[1] = v.y;
      }
      if constexpr (FMA == 1u && KIND == MXF8_K32) { /* a sum of its own, as the GEMM has it: nothing to clear */
        float d[4];
        p8::mma_mxf8_new(d, a, b[0], b[1], s, s);
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) tot[u % 4u][j] = fmaf(scale, d[j], tot[u % 4u][j]);
      } else {
        one_mma<KIND>(c[u % 4u], a, b, s);
        if constexpr (FMA != 0u) {
          if (u % FMA == FMA - 1u) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) tot[u % 4u][j] = fmaf(scale, (float)c[u % 4u][j], tot[u % 4u][j]), c[u % 4u][j] = 0;
          }
        }
      }
    }
  }
  float sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < 16u; i++) sum += (float)c[i / 4u][i % 4u] + tot[i / 4u][i % 4u];
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

template <int KIND, uint32_t BYTES, uint32_t FMA>
double rate_loads(const char* name, uint32_t k, double f16) {
  constexpr uint32_t rounds = 100000u;
  std::vector<uint32_t> in(8, 0x22222222u);
  in[6] = p1::kUnit, in[7] = 0x3F800000u;
  const uint32_t* d = upload(in);
  float* out = device<float>((uint64_t)rt->sm_count * 24u * 32u * 4u);
  const double ms = time_ms(5, [&] {
    if (rate_warps == 16u) k_rate_loads<KIND, 16, BYTES, FMA><<<(uint32_t)rt->sm_count, 16u * 32u, 0, rt->stream>>>(rounds, d, out);
    else if (rate_warps == 8u) k_rate_loads<KIND, 8, BYTES, FMA><<<(uint32_t)rt->sm_count, 8u * 32u, 0, rt->stream>>>(rounds, d, out);
    else k_rate_loads<KIND, 24, BYTES, FMA><<<(uint32_t)rt->sm_count, 24u * 32u, 0, rt->stream>>>(rounds, d, out);
    ok(spk_launched(rt, "rate"));
  });
  const double ns = ms * 1e6 / ((double)rounds * kRateRound), per_sm = rate_warps / ns;
  printf("%-44s %7.2f %14.3f %12.1f %12.2f\n", name, ns, per_sm, per_sm * rt->sm_count * 128.0 * k / 1e3, per_sm / f16);
  return per_sm;
}

template <int KIND, uint32_t WARPS>
void rate_launch(uint32_t rounds, const uint32_t* in, float* out) {
  k_rate<KIND, WARPS><<<(uint32_t)rt->sm_count, WARPS * 32u, 0, rt->stream>>>(rounds, in, out);
  ok(spk_launched(rt, "rate"));
}

/* Prints a line and returns instructions a nanosecond and SM. */
template <int KIND>
double rate(const char* name, uint32_t k, double f16) {
  constexpr uint32_t rounds = 100000u;
  std::vector<uint32_t> in(8, 0x22222222u);
  in[6] = p1::kUnit;
  const uint32_t* d = upload(in);
  float* out = device<float>((uint64_t)rt->sm_count * 24u * 32u * 4u);
  const double ms = time_ms(5, [&] {
    switch (rate_warps) {
      case 8: return rate_launch<KIND, 8>(rounds, d, out);
      case 16: return rate_launch<KIND, 16>(rounds, d, out);
      default: return rate_launch<KIND, 24>(rounds, d, out);
    }
  });
  const double ns = ms * 1e6 / ((double)rounds * kRateRound), per_sm = rate_warps / ns;
  printf("%-44s %7.2f %14.3f %12.1f", name, ns, per_sm, per_sm * rt->sm_count * 128.0 * k / 1e3);
  if (f16 > 0) printf(" %12.2f", per_sm / f16);
  printf("\n");
  return per_sm;
}

int cmd_rate() {
  if (rate_warps != 8u && rate_warps != 16u) rate_warps = 24;
  printf("%u warps on each of %d SMs, operands in registers\n%-44s %7s %14s %12s %12s\n", rate_warps, rt->sm_count, "", "ns/warp", "MMA/ns and SM", "T MAC/s", "x f16's MMAs");
  rate<F16_K16>("warm-up", 16, 0);
  const double f16 = rate<F16_K16>("f16 x f16, m16n8k16", 16, 0);
  rate<BF16_K16>("bf16 x bf16, m16n8k16", 16, f16);
  rate<E4M3_K32>("e4m3 x e4m3, m16n8k32", 32, f16);
  const double m8 = rate<MXF8_K32>("mxf8f6f4 e4m3 x e4m3 ue8m0 1X, m16n8k32", 32, f16);
  const double mx = rate<MXF4_K64>("mxf4 e2m1 x e2m1 ue8m0 2X, m16n8k64", 64, f16);
  rate<U8S8_K32>("u8 x s8, m16n8k32 (M2_NOTES 1.2 ns)", 32, f16);
  rate<U4S4_K64>("u4 x s4, m16n8k64 (M2_NOTES 13.7 ns)", 64, f16);
  rate_loads<BF16_K16, 8, 0>("bf16, B from shared memory by 8 bytes", 16, f16);
  rate_loads<BF16_K16, 8, 2>("  and 4 multiply-adds per 2 MMAs (K04)", 16, f16);
  rate_loads<MXF8_K32, 8, 0>("mxf8, B from shared memory by 8 bytes", 32, f16);
  rate_loads<MXF8_K32, 16, 0>("mxf8, B and its scale by 16 bytes", 32, f16);
  rate_loads<MXF8_K32, 16, 1>("  and 4 multiply-adds per MMA (INT4 codes)", 32, f16);
  rate_loads<MXF4_K64, 8, 0>("mxf4, B from shared memory by 8 bytes", 64, f16);
  /* 64 columns of FP16 activations are four FP16 instructions, or one FP4 instruction a digit. */
  printf("P1's tensor time over K08's: %.2f at four digits (the parity bound needs them), %.2f a digit\n", f16 / mx, f16 / mx / 4);
  /* 32 columns are two BF16 instructions, or one FP8 instruction. */
  printf("The FP8 GEMM's tensor time over K04's: %.2f\n", f16 / m8 / 2);
  return 0;
}

/* ---- an idle device, a busy clock, a cold cache ------------------------------------------------------- */

/* The tensor core at work for `seconds`: the clock of an idle device is a tenth of what a prefill runs at. */
void spin(double seconds) {
  std::vector<uint32_t> in(8, 0x22222222u);
  const uint32_t* d = upload(in);
  float* out = device<float>((uint64_t)rt->sm_count * 16u * 32u * 4u);
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
    rate_launch<BF16_K16, 16>(20000u, d, out);
    ok(spk_rt_sync(rt));
  }
}

/* How the clock comes back after a pause of the host: the time of the same 16,000 instructions a warp, again and again. */
int cmd_ramp() {
  std::vector<uint32_t> in(8, 0x22222222u);
  const uint32_t* d = upload(in);
  float* out = device<float>((uint64_t)rt->sm_count * 16u * 32u * 4u);
  for (double pause : {0.0, 0.02, 0.2, 1.0}) {
    spin(0.5);
    std::this_thread::sleep_for(std::chrono::duration<double>(pause));
    printf("after %.2f s idle, ms of each launch:", pause);
    double total = 0;
    for (int i = 0; i < 400; i++) {
      const auto t0 = std::chrono::steady_clock::now();
      rate_launch<BF16_K16, 16>(1000u, d, out);
      ok(spk_rt_sync(rt));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      total += ms;
      if (i < 6 || i % 50 == 49) printf(" %.3f%s", ms, i == 5 ? " ..." : "");
      if (i % 50 == 49) printf(" (at %.0f ms)", total);
    }
    printf("\n");
  }
  return 0;
}

/* What the tensor core does at this moment, in BF16 instructions a nanosecond and SM (operands in registers, 16 warps):
 * the device changes its clock under load, by a fifth and within a run, and every time changes with it. 0.62 is 2,490 MHz. */
double tensor_now() {
  static const uint32_t* d = nullptr;
  static float* out = nullptr;
  if (!d) {
    void* host = nullptr;
    ok(spk_rt_alloc(rt, 64, SPK_MEM_SCRATCH, &host, (void**)&d));
    ok(spk_rt_alloc(rt, (uint64_t)rt->sm_count * 16u * 32u * 4u, SPK_MEM_SCRATCH, &host, (void**)&out));
    ok(spk_rt_copy(rt, (void*)d, std::vector<uint32_t>(16, 0x22222222u).data(), 64));
  }
  constexpr uint32_t rounds = 3000u;
  ok(spk_rt_sync(rt));
  const auto t0 = std::chrono::steady_clock::now();
  rate_launch<BF16_K16, 16>(rounds, d, out);
  ok(spk_rt_sync(rt));
  const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
  return 16.0 * rounds * kRateRound / ns;
}

__global__ void k_flush(const unsigned long long* p, uint64_t n, unsigned long long* out) {
  unsigned long long s = 0;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) s += p[i];
  if (s == 0x5EEDull) out[0] = s; /* never: the buffer is zeros */
}

/* 64 MB of other data through L2 (25 MB), by plain loads: what was there has left. */
void flush() {
  constexpr uint64_t n = 8u << 20;
  static unsigned long long* buf = nullptr;
  if (!buf) {
    void* host = nullptr;
    ok(spk_rt_alloc(rt, n * 8u + 64u, SPK_MEM_SCRATCH, &host, (void**)&buf));
    ok(spk_rt_copy(rt, buf, std::vector<uint64_t>(n + 8u, 0).data(), n * 8u + 64u));
  }
  k_flush<<<(uint32_t)rt->sm_count * 4u, 256, 0, rt->stream>>>(buf, n, buf + n);
  ok(spk_launched(rt, "flush"));
}

/* Milliseconds of one call of f, from a cold L2 unless `warm`. */
template <class F>
double once(bool warm, F&& f) {
  if (!warm) flush();
  ok(spk_rt_sync(rt));
  const auto t0 = std::chrono::steady_clock::now();
  f();
  ok(spk_rt_sync(rt));
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/* As time_ms, each pass after a flush: the weights and activations of a prefill's matrix come from DRAM. */
template <class F>
double time_cold(int passes, F&& f) {
  std::vector<double> t;
  for (int i = 0; i <= passes; i++) {
    flush();
    ok(spk_rt_sync(rt));
    const auto t0 = std::chrono::steady_clock::now();
    f();
    ok(spk_rt_sync(rt));
    if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return median(t);
}

#include "mxf8.cuh"

/* ---- check ------------------------------------------------------------------------------------------- */

bool same(float a, float b) { return a == b || (a != a && b != b); }

/* A stored matrix through the instruction, against its decode. Scales first ... first + span − 1. */
size_t check_a(uint32_t rows, uint32_t k, uint32_t first, uint32_t span) {
  std::vector<uint8_t> codes((size_t)rows * k / 2u), scales((size_t)rows * k / 32u);
  for (size_t i = 0; i < codes.size(); i++) codes[i] = (uint8_t)mix(i);
  for (size_t i = 0; i < scales.size(); i++) scales[i] = (uint8_t)(first + mix(i ^ 0x5CA1Eull) % span);
  const uint8_t *dc = upload(codes), *ds = upload(scales);
  float* out = device<float>((uint64_t)rows * k * 4u);
  p1::k_decode_a<<<rows / 16u, 32, 0, rt->stream>>>(dc, ds, rows, k, out);
  ok(spk_launched(rt, "decode A"));
  const std::vector<float> got = download<float>(out, (size_t)rows * k);
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); i++) {
    const uint32_t c = (codes[i / 2u] >> (4u * (i & 1u))) & 15u, e = scales[i / 32u], pair = scales[(i / 32u) ^ 1u];
    const float v = e == 255u || pair == 255u ? NAN : (float)ldexp((c & 8u) ? -mag[c & 7u] : mag[c & 7u], (int)e - 127);
    bad += !same(got[i], v);
  }
  return bad;
}

/* Activations through the splitting kernel and back through the instruction, against the grid of mxf4.cuh. */
template <uint32_t D>
size_t check_b(uint32_t rows, uint32_t k) {
  std::vector<uint16_t> x((size_t)rows * k);
  for (size_t i = 0; i < x.size(); i++) x[i] = (uint16_t)(mix(i) & ((mix(i / 32u) & 3u) ? 0xBFFFu : 0x9FFFu)); /* finite FP16, blocks of different sizes */
  const uint16_t* dx = upload(x);
  uint8_t *q = device<uint8_t>((uint64_t)rows * k / 2u * D), *e = device<uint8_t>((uint64_t)rows * k / 32u);
  float* out = device<float>((uint64_t)rows * k * 4u);
  const DigP p = {dx, q, e, rows, k};
  k_p1_digits<D><<<(rows * (k / 32u) + 7u) / 8u, 256, 0, rt->stream>>>(p);
  p1::k_decode_b<D><<<rows / 8u, 32, 0, rt->stream>>>(q, e, rows, k, out);
  ok(spk_launched(rt, "decode B"));
  const std::vector<float> got = download<float>(out, (size_t)rows * k);
  size_t bad = 0;
  for (size_t b = 0; b < got.size() / 32u; b++) {
    uint32_t top = 0;
    for (uint32_t i = 0; i < 32u; i++) top = std::max(top, bits(of_f16(x[32u * b + i])) & 0x7FFFFFFFu);
    const uint32_t s = Digits<D>::scale(top);
    for (uint32_t i = 0; i < 32u; i++) bad += !same(got[32u * b + i], (float)ldexp((double)Digits<D>::grid(of_f16(x[32u * b + i]), s), (int)s - 128 - 3 * (int)(D - 1u)));
  }
  return bad;
}

int cmd_check() {
  size_t bad = 0;
  const std::function<void(const char*, size_t, bool)> line = [&](const char* what, size_t n, bool counts) {
    printf("%-72s %zu wrong%s\n", what, n, counts || !n ? "" : " (information: no checkpoint has such scales)");
    if (counts) bad += n;
  };
  line("W1 [4096 x 768], scales 2^-63 ... 2^64: fragments, scale words, selectors", check_a(4096, 768, 64, 128), true);
  line("W2 [768 x 4096], the same", check_a(768, 4096, 64, 128), true);
  line("scales of every code: subnormal, infinite and NaN products", check_a(256, 768, 0, 256), false);
  line("activations in four digits: every sum on the FP16 grid", check_b<4>(256, 768), true);
  line("in three digits", check_b<3>(256, 768), true);
  check8(line);
  printf(bad ? "FAIL: an instruction is not what the host takes it for; no other result of its prototype counts\n" : "pass\n");
  return bad != 0;
}

/* ---- experts ----------------------------------------------------------------------------------------- */

constexpr uint32_t kMid = 4096, kLat = 768;
constexpr uint64_t kRecord = 3342336ull, kSub[4] = {0, 1572864ull, 1671168ull, 3244032ull};
constexpr uint64_t kW25Record = 1769472ull, kW25Sub[4] = {0, 786432ull, 884736ull, 1671168ull}, kW25Mask = 0x8777788878887888ull;

struct Route {
  uint32_t token, slot, expert;
  float weight;
};

/* What K05 writes: experts in increasing order, their routes by (token, slot), packed. */
void* groups_of(std::vector<Route> r, uint32_t experts, uint32_t rows, uint32_t top) {
  std::sort(r.begin(), r.end(), [](const Route& a, const Route& b) { return a.expert != b.expert ? a.expert < b.expert : a.token != b.token ? a.token < b.token : a.slot < b.slot; });
  const SpkGroupsView at = spk_groups_view(nullptr, experts, rows, top);
  std::vector<int32_t> rec((uintptr_t)at.weight / 4u + at.slots, 0);
  const SpkGroupsView v = spk_groups_view(rec.data(), experts, rows, top);
  int32_t g = -1;
  for (size_t i = 0; i < r.size(); i++) {
    if (g < 0 || v.expert[g] != (int32_t)r[i].expert) v.expert[++g] = (int32_t)r[i].expert;
    v.count[g]++;
    v.token[i] = (int32_t)r[i].token, v.slot[i] = (int32_t)r[i].slot, v.weight[i] = r[i].weight;
  }
  v.size[0] = g + 1;
  return upload(rec);
}

struct Opt {
  uint32_t rows = 0, experts = 512, digits = 4, top = 10, keep = 83;
  int profile = -1, passes = 5;
  bool alone = false;
  std::string slice, dist;
};

struct Layer {
  SpkExpertArgs a = {};
  SpkP1Scratch s = {};
};

/* One call over `rows` rows of activations with these routes; everything the call writes is its own. */
Layer layer(const Opt& o, const void* records, const std::vector<uint16_t>& x, uint32_t rows, const std::vector<Route>& r, const void* norm) {
  Layer l;
  l.a.experts.dev = records, l.a.experts.bytes = o.experts * kRecord, l.a.experts.format = SPK_FMT_MXFP4;
  l.a.experts.n = kMid, l.a.experts.k = kLat, l.a.experts.stride_bytes = kRecord;
  for (int i = 0; i < 4; i++) l.a.experts.sub_offsets[i] = kSub[i];
  const uint64_t R = (uint64_t)rows * o.top;
  l.a.a = upload(x), l.a.groups = groups_of(r, o.experts, rows, o.top);
  l.a.h = device(R * kMid * 2u), l.a.y = device(R * kLat * 4u), l.a.out = device((uint64_t)rows * kLat * 2u);
  l.a.latent_norm_weight = norm, l.a.eps = 1e-6f, l.a.clamp = 16.0f, l.a.rows = rows, l.a.top_k = o.top;
  const SpkGroupsView v = spk_groups_view(nullptr, o.experts, rows, o.top);
  l.s.groups = device((uintptr_t)(v.weight + v.slots));
  l.s.a_codes = device((uint64_t)rows * kLat / 2u * o.digits), l.s.a_scales = device((uint64_t)rows * kLat / 32u);
  l.s.h_codes = l.a.h, l.s.h_scales = device(R * kMid / 32u), l.s.digits = o.digits;
  return l;
}

/* y of one route in FP64 sums, with the kernels' rounding of h: (W2 · fp16(clamped_relu2(W1 · a) / 4)) · weight · 4. */
std::vector<double> route_host(const uint8_t* rec, const uint16_t* a, float weight) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  auto stage = [&](uint64_t codes, uint64_t scales, uint32_t n, uint32_t k, const std::vector<float>& in) {
    std::vector<double> out(n);
    for (uint32_t i = 0; i < n; i++) {
      double s = 0;
      for (uint32_t b = 0; b < k / 32u; b++) {
        double part = 0;
        for (uint32_t c = 32u * b; c < 32u * b + 32u; c++) {
          const uint32_t q = (rec[codes + (uint64_t)i * (k / 2u) + c / 2u] >> (4u * (c & 1u))) & 15u;
          part += (double)((q & 8u) ? -mag[q & 7u] : mag[q & 7u]) * in[c];
        }
        s += ldexp(part, (int)rec[scales + (uint64_t)i * (k / 32u) + b] - 127);
      }
      out[i] = s;
    }
    return out;
  };
  std::vector<float> af(kLat), hf(kMid);
  for (uint32_t i = 0; i < kLat; i++) af[i] = of_f16(a[i]);
  const std::vector<double> h = stage(kSub[0], kSub[1], kMid, kLat, af);
  for (uint32_t i = 0; i < kMid; i++) {
    const float c = 16.0f * tanhf((float)h[i] / 16.0f), r = std::max(c, 0.0f);
    hf[i] = of_f16(to_f16(r * r * 0.25f));
  }
  std::vector<double> y = stage(kSub[2], kSub[3], kLat, kMid, hf);
  for (double& v : y) v *= (double)weight * 4.0;
  return y;
}

double most(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); i++) m = std::max(m, fabs((double)a[i] - b[i]));
  return m;
}

int cmd_experts(Opt o) {
  if (!o.rows) o.rows = 5960;
  std::vector<uint8_t> real;
  const void* records;
  if (!o.slice.empty()) {
    Slice h;
    real = read_slice(o.slice, &h);
    if (h.format != SPK_FMT_MXFP4 || h.n != kMid || h.k != kLat || h.stride != kRecord || h.count < 2u * o.top) return fprintf(stderr, "%s: not MXFP4 records of [4096, 768]\n", o.slice.c_str()), 2;
    o.experts = std::min(h.count, 512u);
    real.resize(o.experts * kRecord);
    records = upload(real);
  } else {
    std::vector<uint64_t> w(o.experts * kRecord / 8u);
    for (size_t i = 0; i < w.size(); i++) w[i] = mix(i);
    for (uint32_t e = 0; e < o.experts; e++) {
      uint8_t* r = (uint8_t*)w.data() + e * kRecord;
      for (uint64_t i = kSub[1]; i < kSub[2]; i++) r[i] = (uint8_t)(117u + r[i] % 4u);
      for (uint64_t i = kSub[3]; i < kRecord; i++) r[i] = (uint8_t)(117u + r[i] % 4u);
    }
    records = upload(w);
  }
  /* The latent a row brings: uniform in −2 … 2, or N(0, 1). Synthetic either way. */
  std::vector<uint16_t> x((size_t)o.rows * kLat), nw(kLat, 0x3F80u);
  for (size_t i = 0; i < x.size(); i++) x[i] = to_f16(o.dist == "gauss" ? normal(i) : (float)(mix(i) % 4001u) / 1000.0f - 2.0f);
  const void* norm = upload(nw);
  std::vector<Route> routes;
  for (uint32_t t = 0; t < o.rows; t++) {
    /* Distinct experts, `keep` of 100 slots kept: at 10 slots and 83 the 8.46 routes a row that pruning leaves. */
    const uint32_t step = 2u * (uint32_t)(mix(t) % (o.experts / 2u)) + 1u, at = (uint32_t)(mix(t ^ 0xA7ull) % o.experts);
    for (uint32_t k = 0; k < o.top; k++)
      if (k == 0 || mix(((uint64_t)t << 8) + k) % 100u < o.keep) routes.push_back({t, k, (at + k * step) % o.experts, 0.05f + 0.01f * k});
  }
  /* --digits 0: one to four digits in the same turns. The scratch is laid out for the most. */
  std::vector<uint32_t> digits = {o.digits};
  if (!o.digits) digits = {1, 2, 3, 4}, o.digits = 4;
  const Layer l = layer(o, records, x, o.rows, routes, norm);
  const size_t ny = (size_t)o.rows * o.top * kLat, no = (size_t)o.rows * kLat;
  printf("%u rows, %zu routes (%.2f a row) over %u %s experts, latent %s; ms a layer from a cold L2: the median of %d turns (the fastest), and for 28 layers.\n"
         "A turn runs every line once, so the device's clock is the same for all of them; x K08 and x K07 are medians of a turn's ratios\n",
         o.rows, routes.size(), (double)routes.size() / o.rows, o.experts, real.empty() ? "random" : "real", o.dist == "gauss" ? "N(0, 1)" : "uniform in -2 ... 2", o.passes);
  /* For scale only: what the production recipe runs in this place, on records of its own format. Random codes. */
  Layer w25 = l;
  {
    std::vector<uint64_t> w(o.experts * kW25Record / 8u);
    for (size_t i = 0; i < w.size(); i++) w[i] = mix(i ^ 0x25ull);
    for (uint32_t e = 0; e < o.experts; e++) {
      uint16_t* r = (uint16_t*)((uint8_t*)w.data() + e * kW25Record);
      for (uint64_t i = kW25Sub[1] / 2u; i < kW25Sub[2] / 2u; i++) r[i] = to_f16(0.01f + 0.02f * (float)(r[i] % 1000u) / 1000.0f);
      for (uint64_t i = kW25Sub[3] / 2u; i < kW25Record / 2u; i++) r[i] = to_f16(0.01f + 0.02f * (float)(r[i] % 1000u) / 1000.0f);
    }
    w25.a.experts.dev = upload(w), w25.a.experts.bytes = o.experts * kW25Record, w25.a.experts.format = SPK_FMT_W25Q2;
    w25.a.experts.stride_bytes = kW25Record, w25.a.experts.aux = kW25Mask;
    for (int i = 0; i < 4; i++) w25.a.experts.sub_offsets[i] = kW25Sub[i];
  }
  static const char* const names[] = {"sm121", "wide", "tall"};
  struct Line {
    std::string name;
    std::function<void()> run;
    SpkP1Scratch s;
    bool p1;
    std::vector<double> t;
  };
  std::vector<Line> lines;
  lines.push_back({"K07 W25Q2", [&] { ok(spk_k_w25_prefill(rt, &w25.a)); }, {}, false, {}});
  lines.push_back({"K08", [&] { ok(spk_k_mxfp4_moe(rt, &l.a)); }, {}, false, {}});
  for (uint32_t d : digits)
    for (uint32_t p = 0; p < 3u; p++) {
      if (o.profile >= 0 && o.profile != (int)p) continue;
      SpkP1Scratch s = l.s;
      s.profile = p, s.digits = d;
      lines.push_back({std::string(names[p]) + " " + std::to_string(d), {}, s, true, {}});
    }
  for (Line& n : lines)
    if (n.p1) n.run = [&l, &n] { ok(spk_p1_mxfp4_prefill(rt, &l.a, &n.s)); };
  spin(0.05);
  const double before = tensor_now();
  for (int turn = 0; turn <= o.passes; turn++)
    for (Line& n : lines) {
      const double ms = once(false, n.run);
      if (turn) n.t.push_back(ms);
    }
  const double after = tensor_now();
  auto ratio = [&](const Line& base, const Line& n) {
    std::vector<double> r;
    for (size_t i = 0; i < n.t.size(); i++) r.push_back(base.t[i] / n.t[i]);
    return median(r);
  };
  /* The results, once more each: y and the normed output against K08's, and the first rows in FP64 when the weights are real. */
  lines[1].run();
  const std::vector<float> y0 = download<float>(l.a.y, ny), o0 = widen(download<uint16_t>(l.a.out, no));
  const uint32_t ref_rows = real.empty() ? 0u : std::min(o.rows, 12u);
  std::vector<double> ref((size_t)ref_rows * o.top * kLat, 0.0);
  std::vector<const Route*> first;
  for (const Route& r : routes)
    if (r.token < ref_rows) first.push_back(&r);
  par_for((uint32_t)first.size(), [&](uint32_t i) {
    const Route& r = *first[i];
    const std::vector<double> y = route_host(real.data() + r.expert * kRecord, x.data() + (size_t)r.token * kLat, r.weight);
    std::copy(y.begin(), y.end(), ref.begin() + ((size_t)r.token * o.top + r.slot) * kLat);
  });
  auto against = [&](const std::vector<float>& y) {
    if (!ref_rows) return;
    const Err e = err(std::vector<float>(y.begin(), y.begin() + ref.size()), ref);
    printf("%-10s y of the first %u rows (%zu routes) against FP64: rel %.2e, max abs %.3e of %.3e\n", "", ref_rows, first.size(), e.rel, e.most, e.peak);
  };
  int bad = 0;
  printf("%-10s %8s %9s %9s  %6s %6s\n", "", "ms", "(fastest)", "28 layers", "x K08", "x K07");
  for (Line& n : lines) {
    std::vector<double> t = n.t;
    const double ms = median(t), least = fastest, k08 = ratio(lines[1], n), k07 = ratio(lines[0], n);
    printf("%-10s %8.2f (%7.2f) %9.1f  %6.2f %6.2f", n.name.c_str(), ms, least, 28 * ms, k08, k07);
    if (!n.p1) {
      printf("%s\n", &n == &lines[0] ? "   the production recipe's experts on random records of their own format: another product" : "");
      if (&n == &lines[1]) against(y0);
      continue;
    }
    n.run();
    const std::vector<float> y1 = download<float>(l.a.y, ny);
    const std::vector<uint16_t> out1 = download<uint16_t>(l.a.out, no);
    const double ry = rel(y1, y0), ro = rel(widen(out1), o0);
    const bool parity = ry <= 5e-3 && ro <= 5e-3;
    printf("   against K08: rel %.1e (y) %.1e (out), max abs %.2e (y) %.2e (out)%s\n", ry, ro, most(y1, y0), most(widen(out1), o0), parity ? "" : "   outside the parity bound 5e-3");
    against(y1);
    bad |= n.s.digits == 4u && !parity;
    if (o.alone) {
      /* G-X1's condition: a row alone has the bits it has in the window. */
      uint32_t wrong = 0;
      for (uint32_t t : {0u, o.rows / 3u, o.rows - 1u}) {
        std::vector<Route> mine;
        for (const Route& r : routes)
          if (r.token == t) mine.push_back({0, r.slot, r.expert, r.weight});
        Layer one = layer(o, records, std::vector<uint16_t>(x.begin() + (size_t)t * kLat, x.begin() + (size_t)(t + 1u) * kLat), 1, mine, norm);
        one.s.profile = n.s.profile, one.s.digits = n.s.digits;
        ok(spk_p1_mxfp4_prefill(rt, &one.a, &one.s));
        const std::vector<float> ya = download<float>(one.a.y, o.top * kLat);
        const std::vector<uint16_t> oa = download<uint16_t>(one.a.out, kLat);
        wrong += memcmp(ya.data(), y1.data() + (size_t)t * o.top * kLat, ya.size() * 4u) != 0 || memcmp(oa.data(), out1.data() + (size_t)t * kLat, oa.size() * 2u) != 0;
      }
      printf("%-10s %u of 3 rows differ from the same row alone\n", "", wrong);
      bad |= wrong != 0;
    }
    fflush(stdout);
  }
  printf("FP16 instructions a ns and SM before and after the turns: %.2f %.2f (0.62 at the full clock)\n", before, after);
  return bad;
}

/* ---- small ------------------------------------------------------------------------------------------- */

int cmd_small(uint32_t rows) {
  constexpr uint32_t n = 512, k = 3072, copies = 64, calls = 256; /* 64 copies, 104 MB: L2 holds none by its next turn */
  const uint64_t stride = (uint64_t)k / 32u * 528u, bytes = stride * (n / 16u);
  std::vector<uint8_t> w(bytes * copies);
  for (size_t i = 0; i < w.size(); i++) {
    const uint64_t h = mix(i % bytes);
    w[i] = i % stride < k * 16u ? ((h & 0x7Fu) == 0x7Fu ? 0x3Cu : (uint8_t)h) : (uint8_t)(118u + h % 6u);
  }
  std::vector<uint16_t> x((size_t)rows * k);
  for (size_t i = 0; i < x.size(); i++) x[i] = to_bf16((float)(mix(i) % 4001u) / 1000.0f - 2.0f);
  SpkLinearArgs a = {};
  const uint8_t* dw = upload(w);
  a.w.bytes = bytes, a.w.format = SPK_FMT_MXFP8_T16, a.w.n = n, a.w.k = k, a.w.stride_bytes = stride;
  a.x = upload(x), a.y = device((uint64_t)rows * n * 2u), a.rows = rows, a.ksplit = 1, a.clamp = 16.0f;
  void* scratch = device(32ull * rows * n * 4u);
  auto run = [&](const char* name, const std::vector<uint16_t>* want, auto&& call) {
    const double us = 1e3 / calls * time_ms(5, [&] {
      for (uint32_t i = 0; i < calls; i++) a.w.dev = dw + (i % copies) * bytes, ok(call());
    });
    std::vector<uint16_t> y = download<uint16_t>(a.y, (size_t)rows * n);
    printf("%-44s %7.2f us %7.1f GB/s%s\n", name, us, bytes / us / 1e3, !want ? "" : *want == y ? "   production's bits" : "   another order of sums");
    return y;
  };
  printf("[%u x %u] MXFP8, %.2f MB, %u row(s), %u calls in a row over %u copies\n", n, k, bytes / 1e6, rows, calls, copies);
  const std::vector<uint16_t> want = run("K03", nullptr, [&] { return spk_k_linear_decode(rt, &a); });
  for (const SpkSmallCut& c : {SpkSmallCut{8, 1, 0, 0, nullptr}, SpkSmallCut{8, 1, 0, 1, nullptr}, SpkSmallCut{8, 4, 0, 0, nullptr}, SpkSmallCut{8, 4, 1, 0, scratch},
                               SpkSmallCut{8, 4, 1, 1, scratch}}) {
    char name[96];
    snprintf(name, sizeof name, "%u slices x %u parts, %s, stagger %u", c.slices, c.parts, c.split ? "a block a part" : "one block a tile", c.stagger);
    run(name, &want, [&] { return spk_small_linear(rt, &a, &c); });
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "";
  Opt o;
  LinOpt lin;
  bool rows_set = false;
  for (int i = 2; i < argc; i++) {
    const std::string f = argv[i];
    if (f == "--alone") {
      o.alone = true;
      continue;
    }
    if (f == "--warm") {
      lin.warm = true;
      continue;
    }
    if (f == "--copy") {
      lin.copy = true;
      continue;
    }
    if (i + 1 >= argc) return fprintf(stderr, "%s needs a value\n", f.c_str()), 2;
    const std::string text = argv[++i];
    if (f == "--slice") {
      o.slice = lin.slice = text;
      continue;
    }
    if (f == "--shape") {
      lin.shape = text;
      continue;
    }
    if (f == "--dist") {
      o.dist = lin.dist = text;
      continue;
    }
    char* end = nullptr;
    const long v = strtol(text.c_str(), &end, 10);
    if (v < 0 || *end) return fprintf(stderr, "%s needs a number\n", f.c_str()), 2;
    if (f == "--rows") o.rows = lin.rows = (uint32_t)v, rows_set = true;
    else if (f == "--experts") o.experts = (uint32_t)v;
    else if (f == "--digits") o.digits = (uint32_t)v;
    else if (f == "--profile") o.profile = lin.profile = (int)v;
    else if (f == "--passes") o.passes = lin.passes = (int)v;
    else if (f == "--top") o.top = (uint32_t)v;
    else if (f == "--keep") o.keep = (uint32_t)v;
    else if (f == "--warps") rate_warps = (uint32_t)v;
    else return fprintf(stderr, "unknown option %s\n", f.c_str()), 2;
  }
  if (cmd == "ramp") return spk_rt_create(0, &rt) == SPK_OK ? cmd_ramp() : 1;
  if (cmd != "rate" && cmd != "check" && cmd != "experts" && cmd != "small" && cmd != "linear" && cmd != "accuracy")
    return fprintf(stderr, "proto_bench rate | check | experts | linear | accuracy | small | ramp (see bench.cu)\n"), 2;
  if (o.top < 1u || o.top > 32u || o.experts < 2u * o.top || o.experts > 512u || o.passes < 1 || o.rows > 8192u) return fprintf(stderr, "1 to 32 slots, twice as many to 512 experts, up to 8192 rows, at least one pass\n"), 2;
  if (cmd == "accuracy" && (lin.slice.empty() || (rows_set && lin.rows < 1u))) return fprintf(stderr, "accuracy needs --slice FILE\n"), 2;
  if (cmd == "accuracy" && !rows_set) lin.rows = 432;
  if ((cmd == "linear" || cmd == "accuracy") && (lin.rows < 9u || lin.profile >= SPK_P8_CUTS)) return fprintf(stderr, "linear: more than 8 rows (K04's GEMM), profiles 0 to %d (from %d on: p1_linear.h's diagnostics)\n", SPK_P8_CUTS - 1, SPK_P8_PROFILES), 2;
  if (spk_rt_create(0, &rt) != SPK_OK) return fprintf(stderr, "no device\n"), 1;
  if (cmd == "rate") return cmd_rate();
  if (cmd == "check") return cmd_check();
  if (cmd == "linear") return cmd_linear(lin);
  if (cmd == "accuracy") return cmd_accuracy(lin);
  if (cmd == "small") return cmd_small(o.rows ? std::min(o.rows, 8u) : 1u);
  return cmd_experts(o);
}

/* bench.cu — the prototypes on the device. For the lane that owns the GPU: this file has been compiled
 * and linked, never run. ../build.sh makes it, ../README.md says what to run and what to expect.
 *
 *   proto_bench rate                  what the tensor core does a nanosecond, by operand format
 *   proto_bench check                 the FP4 instruction against what the CPU tests expect of it
 *   proto_bench experts [options]     P1 against production K08 on one layer's experts, random weights
 *       --rows N (5960) --experts N (512) --digits D (4) --profile P (all) --passes N (5) --alone
 *   proto_bench small [--rows N (1)]  the K03 sketches against production K03, a [512 × 3072] MXFP8 matrix
 *
 * All data is synthetic. Nothing is read from or written to disk. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <type_traits>
#include <vector>

#include "../k03_small_m/k03_small_m.h"
#include "../p1_mxf4/p1_experts.cu" /* its kernels are in an anonymous namespace; `check` launches one of them */
#include "../p1_mxf4/probe.cuh"

namespace {

/* ---- host helpers ---------------------------------------------------------------------------------- */

SpkRt* rt;

void ok(SpkStatus s) {
  if (s == SPK_OK) return;
  fprintf(stderr, "status %d: %s\n", (int)s, spk_rt_last_error(rt));
  exit(1);
}
template <class T = void>
T* device(uint64_t bytes) {
  void *host = nullptr, *dev = nullptr;
  ok(spk_rt_alloc(rt, bytes, SPK_MEM_SCRATCH, &host, &dev));
  return (T*)dev;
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
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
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

enum { F16_K16, BF16_K16, E4M3_K32, MXF4_K64, U8S8_K32, U4S4_K64 };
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
  if constexpr (KIND == MXF4_K64) p1::mma_mxf4<0>(c, a, b, s, s);
  if constexpr (KIND == U8S8_K32) P1_MMA("m16n8k32.row.col.s32.u8.s8.s32", "+r");
  if constexpr (KIND == U4S4_K64) P1_MMA("m16n8k64.row.col.s32.u4.s4.s32", "+r");
#undef P1_MMA
}

constexpr uint32_t kRateWarps = 24, kRateRound = 16;

/* 24 warps an SM, each `rounds` times 16 instructions over four independent sums, operands in registers. */
template <int KIND>
__global__ void __launch_bounds__(kRateWarps * 32, 1) k_rate(uint32_t rounds, const uint32_t* in, float* out) {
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

/* Prints a line and returns instructions a nanosecond and SM. */
template <int KIND>
double rate(const char* name, uint32_t k, double f16) {
  constexpr uint32_t rounds = 100000u;
  std::vector<uint32_t> in(8, 0x22222222u);
  in[6] = p1::kUnit;
  const uint32_t* d = upload(in);
  float* out = device<float>((uint64_t)rt->sm_count * kRateWarps * 32u * 4u);
  const double ms = time_ms(3, [&] {
    k_rate<KIND><<<(uint32_t)rt->sm_count, kRateWarps * 32u, 0, rt->stream>>>(rounds, d, out);
    ok(spk_launched(rt, "rate"));
  });
  const double ns = ms * 1e6 / ((double)rounds * kRateRound), per_sm = kRateWarps / ns;
  printf("%-38s %7.2f %14.3f %12.1f", name, ns, per_sm, per_sm * rt->sm_count * 128.0 * k / 1e3);
  if (f16 > 0) printf(" %12.2f", per_sm / f16);
  printf("\n");
  return per_sm;
}

int cmd_rate() {
  printf("%u warps on each of %d SMs, operands in registers\n%-38s %7s %14s %12s %12s\n", kRateWarps, rt->sm_count, "", "ns/warp", "MMA/ns and SM", "T MAC/s", "x f16's MMAs");
  const double f16 = rate<F16_K16>("f16 x f16, m16n8k16", 16, 0);
  rate<BF16_K16>("bf16 x bf16, m16n8k16", 16, f16);
  rate<E4M3_K32>("e4m3 x e4m3, m16n8k32", 32, f16);
  const double mx = rate<MXF4_K64>("mxf4 e2m1 x e2m1 ue8m0, m16n8k64", 64, f16);
  rate<U8S8_K32>("u8 x s8, m16n8k32 (M2_NOTES 1.2 ns)", 32, f16);
  rate<U4S4_K64>("u4 x s4, m16n8k64 (M2_NOTES 13.7 ns)", 64, f16);
  /* 64 columns of FP16 activations are four FP16 instructions, or one FP4 instruction a digit. */
  printf("P1's tensor time over K08's: %.2f at four digits (the parity bound needs them), %.2f a digit\n", f16 / mx, f16 / mx / 4);
  return 0;
}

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
  auto line = [&](const char* what, size_t n, bool counts) {
    printf("%-72s %zu wrong%s\n", what, n, counts || !n ? "" : " (information: no checkpoint has such scales)");
    if (counts) bad += n;
  };
  line("W1 [4096 x 768], scales 2^-63 ... 2^64: fragments, scale words, selectors", check_a(4096, 768, 64, 128), true);
  line("W2 [768 x 4096], the same", check_a(768, 4096, 64, 128), true);
  line("scales of every code: subnormal, infinite and NaN products", check_a(256, 768, 0, 256), false);
  line("activations in four digits: every sum on the FP16 grid", check_b<4>(256, 768), true);
  line("in three digits", check_b<3>(256, 768), true);
  printf(bad ? "FAIL: the instruction is not what the CPU tests take it for; no other result of P1 counts\n" : "pass\n");
  return bad != 0;
}

/* ---- experts ----------------------------------------------------------------------------------------- */

constexpr uint32_t kMid = 4096, kLat = 768, kTop = 10;
constexpr uint64_t kRecord = 3342336ull, kSub[4] = {0, 1572864ull, 1671168ull, 3244032ull};

struct Route {
  uint32_t token, slot, expert;
  float weight;
};

/* What K05 writes: experts in increasing order, their routes by (token, slot), packed. */
void* groups_of(std::vector<Route> r, uint32_t experts, uint32_t rows) {
  std::sort(r.begin(), r.end(), [](const Route& a, const Route& b) { return a.expert != b.expert ? a.expert < b.expert : a.token != b.token ? a.token < b.token : a.slot < b.slot; });
  const SpkGroupsView at = spk_groups_view(nullptr, experts, rows, kTop);
  std::vector<int32_t> rec((uintptr_t)at.weight / 4u + at.slots, 0);
  const SpkGroupsView v = spk_groups_view(rec.data(), experts, rows, kTop);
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
  uint32_t rows = 0, experts = 512, digits = 4;
  int profile = -1, passes = 5;
  bool alone = false;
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
  const uint64_t R = (uint64_t)rows * kTop;
  l.a.a = upload(x), l.a.groups = groups_of(r, o.experts, rows);
  l.a.h = device(R * kMid * 2u), l.a.y = device(R * kLat * 4u), l.a.out = device((uint64_t)rows * kLat * 2u);
  l.a.latent_norm_weight = norm, l.a.eps = 1e-6f, l.a.clamp = 16.0f, l.a.rows = rows, l.a.top_k = kTop;
  const SpkGroupsView v = spk_groups_view(nullptr, o.experts, rows, kTop);
  l.s.groups = device((uintptr_t)(v.weight + v.slots));
  l.s.a_codes = device((uint64_t)rows * kLat / 2u * o.digits), l.s.a_scales = device((uint64_t)rows * kLat / 32u);
  l.s.h_codes = l.a.h, l.s.h_scales = device(R * kMid / 32u), l.s.digits = o.digits;
  return l;
}

int cmd_experts(Opt o) {
  if (!o.rows) o.rows = 5960;
  std::vector<uint64_t> w(o.experts * kRecord / 8u);
  for (size_t i = 0; i < w.size(); i++) w[i] = mix(i);
  for (uint32_t e = 0; e < o.experts; e++) {
    uint8_t* r = (uint8_t*)w.data() + e * kRecord;
    for (uint64_t i = kSub[1]; i < kSub[2]; i++) r[i] = (uint8_t)(117u + r[i] % 4u);
    for (uint64_t i = kSub[3]; i < kRecord; i++) r[i] = (uint8_t)(117u + r[i] % 4u);
  }
  const void* records = upload(w);
  std::vector<uint64_t>().swap(w);
  std::vector<uint16_t> x((size_t)o.rows * kLat), nw(kLat, 0x3F80u);
  for (size_t i = 0; i < x.size(); i++) x[i] = to_f16((float)(mix(i) % 4001u) / 1000.0f - 2.0f);
  const void* norm = upload(nw);
  std::vector<Route> routes;
  for (uint32_t t = 0; t < o.rows; t++) {
    /* Distinct experts, 85 of 100 slots kept: the 8.46 routes a row that pruning leaves. */
    const uint32_t step = 2u * (uint32_t)(mix(t) % (o.experts / 2u)) + 1u, at = (uint32_t)(mix(t ^ 0xA7ull) % o.experts);
    for (uint32_t k = 0; k < kTop; k++)
      if (k == 0 || mix(((uint64_t)t << 8) + k) % 100u < 83u) routes.push_back({t, k, (at + k * step) % o.experts, 0.05f + 0.01f * k});
  }
  const Layer l = layer(o, records, x, o.rows, routes, norm);
  const size_t ny = (size_t)o.rows * kTop * kLat, no = (size_t)o.rows * kLat;
  printf("%u rows, %zu routes over %u experts, %u digits; ms a layer, and for 28 layers\n", o.rows, routes.size(), o.experts, o.digits);
  const double base = time_ms(o.passes, [&] { ok(spk_k_mxfp4_moe(rt, &l.a)); });
  const std::vector<float> y0 = download<float>(l.a.y, ny), o0 = widen(download<uint16_t>(l.a.out, no));
  printf("%-10s %8.2f %9.1f\n", "K08", base, 28 * base);
  static const char* const names[] = {"sm121", "wide", "tall"};
  int bad = 0;
  for (uint32_t p = 0; p < 3u; p++) {
    if (o.profile >= 0 && o.profile != (int)p) continue;
    SpkP1Scratch s = l.s;
    s.profile = p;
    const double ms = time_ms(o.passes, [&] { ok(spk_p1_mxfp4_prefill(rt, &l.a, &s)); });
    const std::vector<float> y1 = download<float>(l.a.y, ny);
    const std::vector<uint16_t> out1 = download<uint16_t>(l.a.out, no);
    const double ry = rel(y1, y0), ro = rel(widen(out1), o0);
    const bool parity = ry <= 5e-3 && ro <= 5e-3;
    printf("%-10s %8.2f %9.1f   %.2f x K08   rel %.1e (y) %.1e (out)%s\n", names[p], ms, 28 * ms, base / ms, ry, ro, parity ? "" : "   outside the parity bound 5e-3");
    bad |= o.digits == 4u && !parity;
    if (o.alone) {
      /* G-X1's condition: a row alone has the bits it has in the window. */
      uint32_t wrong = 0;
      for (uint32_t t : {0u, o.rows / 3u, o.rows - 1u}) {
        std::vector<Route> mine;
        for (const Route& r : routes)
          if (r.token == t) mine.push_back({0, r.slot, r.expert, r.weight});
        Layer one = layer(o, records, std::vector<uint16_t>(x.begin() + (size_t)t * kLat, x.begin() + (size_t)(t + 1u) * kLat), 1, mine, norm);
        one.s.profile = p;
        ok(spk_p1_mxfp4_prefill(rt, &one.a, &one.s));
        const std::vector<float> ya = download<float>(one.a.y, kTop * kLat);
        const std::vector<uint16_t> oa = download<uint16_t>(one.a.out, kLat);
        wrong += memcmp(ya.data(), y1.data() + (size_t)t * kTop * kLat, ya.size() * 4u) != 0 || memcmp(oa.data(), out1.data() + (size_t)t * kLat, oa.size() * 2u) != 0;
      }
      printf("%-10s %u of 3 rows differ from the same row alone\n", "", wrong);
      bad |= wrong != 0;
    }
  }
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
  for (int i = 2; i < argc; i++) {
    const std::string f = argv[i];
    if (f == "--alone") {
      o.alone = true;
      continue;
    }
    const long v = i + 1 < argc ? atol(argv[++i]) : -1;
    if (v < 0) return fprintf(stderr, "%s needs a number\n", f.c_str()), 2;
    if (f == "--rows") o.rows = (uint32_t)v;
    else if (f == "--experts") o.experts = (uint32_t)v;
    else if (f == "--digits") o.digits = (uint32_t)v;
    else if (f == "--profile") o.profile = (int)v;
    else if (f == "--passes") o.passes = (int)v;
    else return fprintf(stderr, "unknown option %s\n", f.c_str()), 2;
  }
  if (cmd != "rate" && cmd != "check" && cmd != "experts" && cmd != "small") return fprintf(stderr, "proto_bench rate | check | experts | small (see bench.cu)\n"), 2;
  if (o.experts < 2u * kTop || o.experts > 512u || o.passes < 1 || o.rows > 8192u) return fprintf(stderr, "20 to 512 experts, up to 8192 rows, at least one pass\n"), 2;
  if (spk_rt_create(0, &rt) != SPK_OK) return fprintf(stderr, "no device\n"), 1;
  if (cmd == "rate") return cmd_rate();
  if (cmd == "check") return cmd_check();
  if (cmd == "small") return cmd_small(o.rows ? std::min(o.rows, 8u) : 1u);
  return cmd_experts(o);
}

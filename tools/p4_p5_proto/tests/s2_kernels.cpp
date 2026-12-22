/* s2_kernels.cpp — K08 with packed scales (k08_s2.cu) against main's K08 (k06_experts.cu), both run by the
 * emulator over the same experts, routes and activations: h, y and out must be the same bits, and the
 * KL divergence between the next-token distributions they lead to exactly 0. */
#include "harness.h"

#include "../kernels/k08_s2.cuh"
#include "../kernels/sparkplug_s2.h"

DECLARE_LAUNCHERS(s2)
extern "C" SpkStatus s2_rt_s2_pack(SpkRt*, const SpkWeight*, void*, uint32_t, SpkS2Stats*);

constexpr uint64_t kCodes = (uint64_t)kMid * kLat / 2; /* bytes of a matrix's codes */

/* Far rows by the definition, counted from the checkpoint's bytes. */
struct Far { uint32_t w1 = 0, w2 = 0, most_w1 = 0; };
static bool far_row(const uint8_t* e, uint32_t groups, bool w2) {
  const uint32_t lo = *std::min_element(e, e + groups), hi = *std::max_element(e, e + groups);
  return hi - lo > 3 || (w2 && lo == 255);
}
static Far count_far(const Experts& x) {
  Far f;
  for (uint32_t e = 0; e < x.n; e++) {
    uint32_t one = 0;
    for (uint32_t r = 0; r < kMid; r++) one += far_row(x.scales(e, 1) + r * 24, 24, false);
    for (uint32_t r = 0; r < kLat; r++) f.w2 += far_row(x.scales(e, 2) + r * 128, 128, true);
    f.w1 += one, f.most_w1 = max(f.most_w1, one);
  }
  return f;
}

/* Overwrites what a call with S2 planes must not read: the W2 exponents of every packed row (and, with the
 * planes in a buffer of their own, all of W1's). */
static void poison(Experts& x, const uint8_t* planes, uint64_t stride, bool w1) {
  for (uint32_t e = 0; e < x.n; e++) {
    if (w1) memset(x.scales(e, 1), 0x3C, s2::kPlane);
    for (uint32_t r = 0; r < kLat; r++)
      if (planes[e * stride + s2::kBases + r] != 255) memset(x.scales(e, 2) + r * 128, 0x3C, 128);
  }
}

struct Pair {
  Experts plain, in_place, beside;
  Memory image;
  SpkS2Stats stats;
  Pair(Runtime& rt, const Experts& x) : plain(x), in_place(x), beside(x), image((uint64_t)x.n * s2::kPlane) {
    const Far f = count_far(x);
    SpkWeight w = in_place.weight();
    Memory scratch((uint64_t)x.n * s2::kPlane);
    CHECK(s2_rt_s2_pack(&rt.rt, &w, scratch.as(), 1, &stats) == SPK_OK, "%s", rt.rt.err);
    CHECK(stats.experts == x.n && stats.w1_far == f.w1 && stats.w2_far == f.w2 && stats.most_w1_far == f.most_w1, "far rows %u, %u, %u and not %u, %u, %u", stats.w1_far, stats.w2_far,
          stats.most_w1_far, f.w1, f.w2, f.most_w1);
    CHECK(stats.changed == 0 && stats.usable == 1, "%u exponents changed", stats.changed);
    SpkS2Stats again;
    w = beside.weight();
    CHECK(s2_rt_s2_pack(&rt.rt, &w, image.as(), 0, &again) == SPK_OK && memcmp(&again, &stats, sizeof stats) == 0, "%s", rt.rt.err);
    CHECK(memcmp(beside.mem.as(), x.mem.as(), x.mem.bytes()) == 0, "packing without `install` changed the experts");
    for (uint32_t e = 0; e < x.n; e++) CHECK(memcmp(in_place.scales(e, 1), image.as() + (uint64_t)e * s2::kPlane, s2::kPlane) == 0, "record %u", e);
    poison(in_place, in_place.scales(0, 1), kRecord[MXFP4], false);
    poison(beside, image.as(), s2::kPlane, true);
  }
  SpkWeight weight(bool side) const {
    SpkWeight w = (side ? beside : in_place).weight();
    w.aux = (uint64_t)(side ? image.as() : in_place.scales(0, 1));
    return w;
  }
};

/* One call on both paths. */
static void compare(Runtime& rt, const Pair& p, const Groups& g, Rng& rng, bool side, const char* what) {
  Call a(p.plain, g, rng, true);
  Call b(a);
  b.args.experts = p.weight(side);
  run(rt, main_k_mxfp4_moe, a, "main");
  run(rt, s2_k_mxfp4_moe, b, "S2");
  bool ok = true;
  for (size_t i = 0; i < g.routes.size(); i++) /* a slot without a route has garbage in h */
    ok = ok && memcmp(a.h.as() + g.slot_of(i) * kMid * 2ull, b.h.as() + g.slot_of(i) * kMid * 2ull, kMid * 2) == 0;
  CHECK(ok, "%s: h", what);
  CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%s", what);
}

/* The lines of the experts' records that a call reads. */
static uint64_t lines_read(Runtime& rt, Launcher launch, const Experts& x, const SpkWeight& w, const Groups& g, Rng& rng) {
  Call c(x, g, rng, false);
  c.args.experts = w;
  emu::watches.clear();
  emu::watch("experts", x.mem.as(), x.mem.bytes());
  run(rt, launch, c, "a watched call");
  const uint64_t n = emu::watches[0].touched();
  emu::watches.clear();
  return n;
}

/* Windows of `rows` rows under the three roundings; experts with many far rows and exponents of 0 and 255
 * (kind 0), with none (1), with nearly as many as fit (2: a far row in 0.37 of 4,096, 1,674 fit). */
static void windows(uint32_t kind, uint32_t rows, uint32_t n_experts) {
  Runtime rt;
  Rng rng(11 + kind + 10 * rows);
  const Spread spread[3] = {{0.15, true}, {0.0, false}, {0.37, false}};
  const Experts x(MXFP4, n_experts, rng, spread[kind]);
  const Pair p(rt, x);
  if (kind == 1) CHECK(p.stats.w1_far + p.stats.w2_far == 0, "far rows where none was asked for");
  if (kind != 1) CHECK(p.stats.w1_far > 100 && p.stats.w2_far > 20, "too few far rows for the test");
  size_t routes = 0;
  for (int rounding = 0; rounding < 3; rounding++) {
    emu::cfg.rounding = rounding;
    emu::cfg.seed = 100 * rows + rounding + 7 * kind;
    const uint32_t top_k = rounding == 2 && rows <= 9 ? 10 : 4;
    const Groups g(random_routes(rng, rows, top_k, x.n, rounding == 1 ? 0 : 1, min(top_k, x.n), rounding == 2), x.n, rows, top_k);
    char what[96];
    snprintf(what, sizeof what, "kind %u, %u rows, %zu routes, rounding %d", kind, rows, g.routes.size(), rounding);
    compare(rt, p, g, rng, (rows + rounding + kind) % 2, what);
    routes += g.routes.size();
  }
  ok("%2u rows, %3zu routes, %5.1f%% of W1's and %5.1f%% of W2's rows far: h, y and out of S2 have main's bits", rows, routes, 100.0 * p.stats.w1_far / (x.n * kMid),
     100.0 * p.stats.w2_far / (x.n * kLat));
}

/* A prefill window, and routes outside the window, which both leave out. */
static void routes_outside(uint32_t rows) {
  Runtime rt;
  Rng rng(21);
  const Experts x(MXFP4, 5, rng, {0.1, false});
  const Pair p(rt, x);
  std::vector<Route> r = random_routes(rng, rows, 4, x.n, 0, 3, true);
  r.push_back({rows, 1, 0, 0.5f});
  r.push_back({0xFFFFFFF0u, 2, 1, 0.5f});
  r.push_back({0, 3, 4, 0.5f});
  const Groups g(std::move(r), x.n, rows, 4);
  Call a(p.plain, g, rng, true);
  Call b(a);
  b.args.experts = p.weight(false);
  run(rt, main_k_mxfp4_moe, a, "main");
  run(rt, s2_k_mxfp4_moe, b, "S2");
  CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%u rows", rows);
  ok("%u rows with routes that lie outside the window: y and out have main's bits", rows);
}

/* KL. Exactly 0 with the packing; not 0 when far rows are cut to what two bits can say. */
static void kl() {
  Runtime rt;
  Rng rng(31);
  const Experts x(MXFP4, 8, rng, {0.15, false});
  const Pair p(rt, x);
  Experts cut(x);
  for (uint32_t e = 0; e < cut.n; e++)
    for (int m = 1; m <= 2; m++)
      for (uint32_t r = 0; r < (m == 1 ? kMid : kLat); r++) {
        const uint32_t groups = m == 1 ? 24 : 128;
        uint8_t* const s = cut.scales(e, m) + r * groups;
        const uint8_t lo = *std::min_element(s, s + groups);
        for (uint32_t i = 0; i < groups; i++) s[i] = min(s[i], (uint8_t)(lo + 3));
      }
  const Groups g(random_routes(rng, 8, 6, x.n, 4, 6, false), x.n, 8, 6);
  Call a(p.plain, g, rng, false);
  Call b(a), c(a);
  b.args.experts = p.weight(false);
  c.args.experts = cut.weight();
  run(rt, main_k_mxfp4_moe, a, "main");
  run(rt, s2_k_mxfp4_moe, b, "S2");
  run(rt, main_k_mxfp4_moe, c, "main on cut scales");
  const double exact = kl_of_outputs(a.out, b.out, 8), lossy = kl_of_outputs(a.out, c.out, 8);
  CHECK(exact == 0.0, "KL %g", exact);
  CHECK(lossy > 1e-9, "the KL of a lossy packing is %g: this test cannot see a difference", lossy);
  ok("KL(main | S2) = %.5f nats, exactly 0; without the far rows' own bytes it would be %.2e", exact, lossy);
}

/* What a call reads of an expert's record: main all of it, S2 58,112 bytes of scales and what far rows add. */
static void bytes_read(double far, uint32_t rows) {
  Runtime rt;
  Rng rng(41);
  const Experts x(MXFP4, 6, rng, {far, false});
  const Pair p(rt, x);
  const Groups g(random_routes(rng, rows, 4, x.n, 3, 4, false), x.n, rows, 4);
  const uint64_t all = lines_read(rt, main_k_mxfp4_moe, p.plain, p.plain.weight(), g, rng);
  const uint64_t some = lines_read(rt, s2_k_mxfp4_moe, p.in_place, p.weight(false), g, rng);
  CHECK(all == g.groups * (kRecord[MXFP4] / 128), "main reads %llu lines of %u experts", (unsigned long long)all, g.groups);
  uint64_t want = g.groups * ((2 * kCodes + s2::kOver) / 128);
  for (uint32_t i = 0; i < g.groups; i++) { /* and the lines of its far rows' own bytes */
    const uint32_t e = (uint32_t)g.mem.as<int32_t>()[1 + i];
    uint32_t w1 = 0, w2 = 0;
    for (uint32_t r = 0; r < kMid; r++) w1 += far_row(p.plain.scales(e, 1) + r * 24, 24, false);
    for (uint32_t r = 0; r < kLat; r++) w2 += far_row(p.plain.scales(e, 2) + r * 128, 128, true);
    want += (w1 * 24 + 127) / 128 + w2;
  }
  CHECK(some == want, "S2 reads %llu lines, not %llu", (unsigned long long)some, (unsigned long long)want);
  ok("%2u rows, %2.0f%% of the rows far: %llu bytes an expert, main %llu (%.2f%% less)", rows, 100 * far, (unsigned long long)(some * 128 / g.groups), (unsigned long long)(all * 128 / g.groups),
     100.0 * (double)(all - some) / (double)all);
}

/* More far rows than a plane has room for: the call says so and leaves the experts alone. */
static void too_many_far() {
  Runtime rt;
  Rng rng(51);
  const Experts x(MXFP4, 2, rng, {0.45, false});
  CHECK(count_far(x).most_w1 > s2::kOverRows, "not enough far rows for the test");
  Experts y(x);
  Memory image(2ull * s2::kPlane);
  SpkWeight w = y.weight();
  SpkS2Stats st;
  CHECK(s2_rt_s2_pack(&rt.rt, &w, image.as(), 1, &st) == SPK_OK && !st.usable, "%u far rows of W1 in an expert were taken", st.most_w1_far);
  CHECK(memcmp(x.mem.as(), y.mem.as(), x.mem.bytes()) == 0, "an unusable packing was installed");
  ok("%u far rows of W1 in one expert: not usable, and nothing is installed", st.most_w1_far);
}

/* With packed scales too, a call whose h has too little room is an error: up to eight rows, and above. */
static void too_little_room() {
  Runtime rt;
  Rng rng(61);
  const Experts x(MXFP4, 4, rng, {0.1, false});
  const Pair p(rt, x);
  for (uint32_t rows : {3u, 16u}) {
    const Groups g(random_routes(rng, rows, 4, x.n, 1, x.n, false), x.n, rows, 4);
    Call a(p.plain, g, rng, false);
    a.args.experts = p.weight(false);
    a.args.chunk_rows = rows - 1;
    refused(rt, s2_k_mxfp4_moe, a, "K08 with packed scales");
  }
  ok("K08 with packed scales refuses a call whose h has too little room, before it writes");
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && !strcmp(argv[1], "--quick");
  std::vector<std::function<void()>> parts = {too_little_room};
  if (quick) {
    for (uint32_t rows : {1u, 3u, 9u}) parts.push_back([=] { windows(0, rows, 6); });
  } else {
    for (uint32_t kind = 0; kind < 3; kind++)
      for (uint32_t rows : {1u, 2u, 3u, 4u, 8u, 9u, 16u, 24u}) parts.push_back([=] { windows(kind, rows, 10); });
    for (uint32_t rows : {3u, 70u}) parts.push_back([=] { routes_outside(rows); });
    parts.push_back(kl);
    for (double far : {0.0, 0.15})
      for (uint32_t rows : {3u, 16u}) parts.push_back([=] { bytes_read(far, rows); });
    parts.push_back(too_many_far);
  }
  parallel(parts);
  return 0;
}

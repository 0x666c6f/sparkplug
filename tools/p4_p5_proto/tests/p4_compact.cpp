/* p4_compact.cpp — a step's expert scratch by entry (patches/p4-compact.patch, SPK_K06_COMPACT = 1) against
 * main's scratch by (row, slot): the same kernels, run by the emulator over random routings. */
#include "harness.h"

DECLARE_LAUNCHERS(compact)

/* The first byte from which on a buffer is as `scribble` left it. */
static size_t high_water(const Memory& m) {
  size_t n = m.bytes();
  while (n > 0 && m.as()[n - 1] == 0xC5) n--;
  return n;
}

/* Records that K05 does not write: main leaves out a route of a row, a slot or an expert there is not, and so must the
 * scratch by entry. It has no place for more routes than there are slots: those past them are lost, and nothing is
 * written past h and y (their guards see it). */
static void strays(Format f, uint32_t rows) {
  Runtime rt;
  Rng rng(81 + f + rows);
  const Experts x(f, 8, rng);
  const Launcher before = f == W25 ? main_k_w25_decode : main_k_mxfp4_moe, after = f == W25 ? compact_k_w25_decode : compact_k_mxfp4_moe;
  const uint32_t top_k = 4;
  for (const bool full : {false, true}) {
    std::vector<Route> r = random_routes(rng, rows, top_k, x.n - 3, full ? top_k : 0, full ? top_k : 2, true);
    add_strays(r, rows, top_k, x.n);
    CHECK(full == (r.size() > rows * top_k), "%zu routes and %u slots", r.size(), rows * top_k);
    const Groups g(std::move(r), x.n, rows, top_k);
    g.too_many();
    Call a(x, g, rng, true);
    Call b(a);
    run(rt, before, a, "main");
    run(rt, after, b, "compact");
    CHECK(full || same(a.out, b.out, a.out.bytes(), "out"), "%s, %u rows with strays", f == W25 ? "W25" : "MXFP4", rows);
  }
  ok("%s, %u rows with routes of rows, slots and experts there are not: out has main's bits, and with more routes than slots h and y end where they should", f == W25 ? "W25" : "MXFP4", rows);
}

int main(int argc, char** argv) {
  const bool quick = options(argc, argv, {"--quick"})[0];
  Runtime rt;
  uint32_t calls = 0;
  uint64_t routes = 0, slots = 0;
  for (Format f : {W25, MXFP4}) {
    Rng rng(61 + f);
    const Experts x(f, quick ? 6 : 14, rng);
    const Launcher before = f == W25 ? main_k_w25_decode : main_k_mxfp4_moe, after = f == W25 ? compact_k_w25_decode : compact_k_mxfp4_moe;
    std::vector<uint32_t> windows = quick ? std::vector<uint32_t>{3, 8} : std::vector<uint32_t>{1, 2, 3, 4, 5, 8};
    if (f == W25) windows.push_back(16);
    if (f == W25 && !quick) windows.push_back(24);
    for (uint32_t rows : windows)
      for (int rounding = 0; rounding < 3; rounding++) {
        emu::cfg.rounding = rounding;
        emu::cfg.seed = 10 * rows + rounding;
        const uint32_t top_k = rounding == 1 ? 10 : 4, most = min(top_k, x.n);
        /* As the router leaves a row (its first slots), full rows, and slots in any order. */
        const Groups g(random_routes(rng, rows, top_k, x.n, rounding == 2 ? most : 0, most, rounding == 1), x.n, rows, top_k);
        Call a(x, g, rng, true);
        Call b(a);
        run(rt, before, a, "main");
        run(rt, after, b, "compact");
        char what[96];
        snprintf(what, sizeof what, "%s, %u rows, %zu routes, rounding %d", f == W25 ? "W25" : "MXFP4", rows, g.routes.size(), rounding);
        CHECK(same(a.out, b.out, a.out.bytes(), "out"), "%s", what);
        for (size_t i = 0; i < g.routes.size(); i++) {
          CHECK(memcmp(a.h.as() + g.slot_of(i) * kMid * 2ull, b.h.as() + i * kMid * 2ull, kMid * 2) == 0, "%s: h of entry %zu", what, i);
          CHECK(memcmp(a.y.as() + g.slot_of(i) * kLat * 4ull, b.y.as() + i * kLat * 4ull, kLat * 4) == 0, "%s: y of entry %zu", what, i);
        }
        CHECK(high_water(b.h) <= g.routes.size() * kMid * 2 && high_water(b.y) <= g.routes.size() * kLat * 4, "%s: something was written past the last entry", what);
        CHECK(kl_of_outputs(a.out, b.out, rows) == 0.0, "%s: KL", what);
        calls++, routes += g.routes.size(), slots += rows * top_k;
      }
  }
  ok("%u step calls, W25 and MXFP4: out has main's bits, h and y are main's at their entries, KL exactly 0", calls);
  ok("%llu routes in %llu slots: y written %llu bytes, main %llu", (unsigned long long)routes, (unsigned long long)slots, (unsigned long long)routes * kLat * 4, (unsigned long long)slots * kLat * 4);
  if (quick) return 0;

  /* Prefill keeps its slots. */
  Rng rng(71);
  const Experts x(W25, 5, rng);
  const Groups g(random_routes(rng, 40, 4, x.n, 0, 4, false), x.n, 40, 4);
  Call a(x, g, rng, true);
  Call b(a);
  run(rt, main_k_w25_prefill, a, "main");
  run(rt, compact_k_w25_prefill, b, "compact");
  CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "prefill");
  ok("a prefill call is as before");
  parallel({[] { strays(W25, 3); }, [] { strays(W25, 8); }, [] { strays(MXFP4, 3); }});
  return 0;
}

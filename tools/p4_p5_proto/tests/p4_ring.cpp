/* p4_ring.cpp — K07 with h in a ring (k07_ring.cu) against main's K07 (k_expert_gemm), run by the emulator: y
 * and out must be the same bits, whatever the order the blocks come in and however far some of them fall
 * behind, and h must stay inside the ring. proto.py also builds it for a ring of three places and for one of
 * a single place, where every chunk's W1 has to wait for the W2 of the chunk before, and its W2 for its W1. */
#include "harness.h"

DECLARE_LAUNCHERS(ring)
uint32_t ring_expert_ring_slots();

/* Prefill windows whose experts have the given numbers of routes: `sizes[e]` rows chose expert e. */
static std::vector<Route> routes_of(Rng& rng, const std::vector<uint32_t>& sizes, uint32_t rows, uint32_t top_k) {
  std::vector<uint32_t> used(rows, 0);
  std::vector<Route> r;
  for (uint32_t e = 0; e < sizes.size(); e++) {
    std::vector<uint32_t> free;
    for (uint32_t t = 0; t < rows; t++)
      if (used[t] < top_k) free.push_back(t);
    CHECK(free.size() >= sizes[e], "expert %u wants %u of %zu rows", e, sizes[e], free.size());
    for (uint32_t i = 0; i < sizes[e]; i++) {
      std::swap(free[i], free[i + rng.below((uint32_t)free.size() - i)]);
      const uint32_t t = free[i];
      r.push_back({t, e, used[t]++, 0.02f + 0.3f * (float)rng.unit()});
    }
  }
  return r;
}

static void compare(uint32_t seed, int rounding, int sms, int resident, const std::vector<uint32_t>& sizes, uint32_t rows, uint32_t top_k, const char* what, bool strays = false) {
  Runtime rt;
  rt.rt.sm_count = sms;
  emu::cfg.rounding = rounding;
  emu::cfg.seed = seed;
  emu::cfg.resident = resident;
  emu::cfg.pauses = 50;
  Rng rng(seed);
  const Experts x(W25, (uint32_t)sizes.size(), rng);
  std::vector<Route> routes = routes_of(rng, sizes, rows, top_k);
  if (strays) add_strays(routes, rows, top_k, x.n);
  const Groups g(std::move(routes), x.n, rows, top_k);
  if (strays) g.too_many();
  Call a(x, g, rng, true);
  Call b(a);
  /* A ring takes its slots of h; the test's rows are fewer than a real pass has, so its room is given by hand. */
  Memory h((size_t)ring_expert_ring_slots() * kMid * 2);
  b.args.h = h.as();
  b.args.chunk_rows = rows - 1;
  run(rt, main_k_w25_prefill, a, "main");
  for (uint32_t again = 0; again < 2; again++) { /* the second call finds the state the first one left */
    b.scribble();
    run(rt, ring_k_w25_prefill, b, "ring");
    CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%s, call %u", what, again);
  }
  CHECK(kl_of_outputs(a.out, b.out, min(rows, 32u)) == 0.0, "%s: KL", what);
  uint32_t chunks = 0;
  for (uint32_t n : sizes) chunks += (n + 95) / 96;
  ok("%s: %zu routes in %u chunks over %u places, %d blocks, %d resident, rounding %d: y and out have main's bits", what, g.routes.size(), chunks, ring_expert_ring_slots() / 96, sms,
     resident, rounding);
}

/* A call with fewer slots in h than it has routes is the ring's, and where they are too few for a ring, the experts
 * are not W25 or their records are off the 16 bytes that a load of the ring's brings, an error. */
static void too_little_room() {
  Runtime rt;
  Rng rng(91);
  const Experts w25(W25, 4, rng), fp4(MXFP4, 4, rng);
  const struct { const char* what; const Experts& x; Launcher launch; uint32_t rows; } calls[] = {
      {"K06, one stream", w25, ring_k_w25_decode, 3},   {"K06, eight streams", w25, ring_k_w25_decode, 16}, {"K07, a short pass", w25, ring_k_w25_prefill, 8},
      {"K07, a long pass", w25, ring_k_w25_prefill, 240}, {"K08, a step", fp4, ring_k_mxfp4_moe, 3},          {"K08, a pass", fp4, ring_k_mxfp4_moe, 40},
  };
  for (const auto& c : calls) {
    const Groups g(random_routes(rng, c.rows, 10, c.x.n, 1, c.x.n, false), c.x.n, c.rows, 10);
    Call a(c.x, g, rng, false);
    a.args.chunk_rows = min(c.rows - 1, (ring_expert_ring_slots() - 1) / 10);
    refused(rt, c.launch, a, c.what);
  }
  const Groups g(random_routes(rng, 240, 10, 2, 1, 2, false), 2, 240, 10);
  Call a(w25, g, rng, false);
  a.args.chunk_rows = 239; /* enough for a ring */
  a.args.experts.dev = w25.mem.as() + 8, a.args.experts.bytes = 2 * kRecord[W25];
  refused(rt, ring_k_w25_prefill, a, "K07, records off 16 bytes");
  ok("K06, K07 and K08 refuse a call whose h has too little room, and the ring records off 16 bytes, before they write");
}

int main(int argc, char** argv) {
  const bool quick = options(argc, argv, {"--quick"})[0];
  std::vector<std::function<void()>> parts = {too_little_room};
  const auto strays = [] { compare(11, 1, 3, 5, {5, 95, 3, 17, 0, 0, 0}, 240, 10, "with routes of rows, slots and experts there are not", true); };
  if (quick) {
    for (uint32_t seed = 1; seed <= 6; seed++) parts.push_back([=] { compare(seed, seed % 3, 2 + seed % 4, 5, {5, 100, 3, 17, 0, 9, 2, 30}, 240, 10, "a few chunks"); });
    parts.push_back(strays);
  } else {
    /* Groups of one route, of a full chunk, of one more, and nobody. */
    const std::vector<uint32_t> edges = {1, 96, 97, 0, 8, 49, 200, 3};
    parts.push_back([=] { compare(1, 0, 3, 5, edges, 256, 10, "chunks at their limits"); });
    parts.push_back([=] { compare(2, 1, 7, 7, edges, 256, 10, "more blocks"); });
    parts.push_back([=] { compare(3, 2, 6, 2, edges, 256, 10, "blocks that are not resident at once"); });
    parts.push_back([=] { compare(4, 0, 1, 1, {5, 100, 20}, 240, 10, "one block"); });
    parts.push_back(strays);
    /* Many small chunks: laps of the ring. */
    for (uint32_t seed = 5; seed < 11; seed++)
      parts.push_back([=] {
        Rng rng(77 + seed);
        std::vector<uint32_t> small(ring_expert_ring_slots() / 96 + 24);
        for (uint32_t& n : small) n = 1 + rng.below(12);
        compare(seed, seed % 3, 2 + seed % 5, 6, small, 240, 10, "small chunks, more than one lap");
      });
  }
  parallel(parts);
  return 0;
}

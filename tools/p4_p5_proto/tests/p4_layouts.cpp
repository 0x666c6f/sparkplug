/* p4_layouts.cpp — where an expert's output waits for the reduction, in four layouts, over random routings
 * (no emulator, no kernels). Rows T, top_k slots a row, an entry a route, experts u in the record's order.
 *
 *   sparse   y[u · T + t]         spark.cu v7, COMPACT_SLOT = false: every (expert, row), taken or not
 *   compact  y[t · top_k + s]     spark.cu v7, COMPACT_SLOT = true
 *   slot     y[t · top_k + s]     sparkplug's main
 *   entry    y[i], and entry_of   patches/p4-compact.patch: the routes that exist, one after another
 *
 * Checked: no two routes share a place and none lies outside; `compact` is `slot`, address for address; a
 * reduction gives the same bits from every layout as long as it adds in the same order. spark.cu adds a row's
 * experts in the record's order, sparkplug in the order of the slots: those two orders do not give the same
 * bits, so the layout can be taken over and the loop cannot. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <set>
#include <tuple>
#include <vector>

#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      printf("FAILED %s:%d: %s — ", __FILE__, __LINE__, #cond); \
      printf(__VA_ARGS__);                                      \
      printf("\n");                                             \
      exit(1);                                                  \
    }                                                           \
  } while (0)

constexpr uint32_t kTopK = 10, kLat = 768, kExperts = 512;

static uint64_t rng_state = 3;
static uint32_t below(uint32_t n) {
  rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)((rng_state >> 33) * n >> 31);
}

struct Entry { uint32_t expert, u, t, s; };

/* A row's sum over `order` (places in y), as the kernels add: from +0, FP32. */
static std::vector<float> reduce(const std::vector<float>& y, const std::vector<uint64_t>& order) {
  std::vector<float> r(kLat, 0.0f);
  for (uint64_t at : order)
    for (uint32_t j = 0; j < kLat; j++) r[j] += y[at * kLat + j];
  return r;
}
static bool equal(const std::vector<float>& a, const std::vector<float>& b) { return memcmp(a.data(), b.data(), a.size() * 4) == 0; }

int main() {
  uint32_t rounds = 0, rows_seen = 0, order_matters = 0;
  uint64_t routes_seen = 0;
  for (uint32_t T : {1u, 3u, 4u, 8u, 16u, 24u})
    for (uint32_t round = 0; round < 40; round++, rounds++) {
      /* The router's record: experts in increasing order, a group's routes by (row, slot). */
      std::vector<Entry> e;
      const uint32_t pool = round % 2 ? kExperts : 20; /* few experts: many shared */
      for (uint32_t t = 0; t < T; t++) {
        const uint32_t k = round % 4 == 3 ? kTopK : below(kTopK + 1);
        std::set<uint32_t> mine;
        while (mine.size() < k) mine.insert(below(pool));
        std::vector<uint32_t> v(mine.begin(), mine.end());
        for (uint32_t i = k; i > 1; i--) std::swap(v[i - 1], v[below(i)]); /* slots follow the scores, not the ids */
        for (uint32_t s = 0; s < k; s++) e.push_back({v[s], 0, t, s});
      }
      std::sort(e.begin(), e.end(), [](const Entry& a, const Entry& b) { return std::tie(a.expert, a.t, a.s) < std::tie(b.expert, b.t, b.s); });
      uint32_t U = 0;
      for (size_t i = 0; i < e.size(); i++) e[i].u = i && e[i].expert == e[i - 1].expert ? U - 1 : U++;

      struct Layout { const char* name; uint64_t places; std::vector<uint64_t> at; std::vector<float> y; };
      Layout l[4] = {{"sparse", (uint64_t)T * kTopK * T, {}, {}}, {"compact", T * kTopK, {}, {}}, {"slot", T * kTopK, {}, {}}, {"entry", e.size(), {}, {}}};
      std::vector<int32_t> entry_of(T * kTopK, -1);
      for (size_t i = 0; i < e.size(); i++) {
        l[0].at.push_back((uint64_t)e[i].u * T + e[i].t);
        l[1].at.push_back((uint64_t)e[i].t * kTopK + e[i].s);
        l[2].at.push_back((uint64_t)e[i].t * kTopK + e[i].s);
        l[3].at.push_back(i);
        entry_of[e[i].t * kTopK + e[i].s] = (int32_t)i;
      }
      CHECK(U <= T * kTopK, "%u experts for %u routes at most", U, T * kTopK);
      CHECK(l[1].at == l[2].at, "COMPACT_SLOT is not sparkplug's layout");

      std::vector<float> out(e.size() * kLat); /* what W2 computes for each route: many binades */
      for (float& v : out) v = ldexpf((float)below(1u << 24) / (1u << 23) - 1.0f, (int)below(24) - 12);
      for (Layout& x : l) {
        CHECK(std::set<uint64_t>(x.at.begin(), x.at.end()).size() == e.size(), "%s: two routes in one place", x.name);
        for (uint64_t at : x.at) CHECK(at < x.places, "%s: place %llu of %llu", x.name, (unsigned long long)at, (unsigned long long)x.places);
        x.y.assign(x.places * kLat, NAN); /* a place nobody wrote must not be read */
        for (size_t i = 0; i < e.size(); i++) memcpy(&x.y[x.at[i] * kLat], &out[i * kLat], kLat * 4);
      }
      for (uint32_t t = 0; t < T; t++, rows_seen++) {
        std::vector<uint64_t> by_slot[4], by_expert[4];
        for (uint32_t s = 0; s < kTopK; s++)
          if (const int32_t i = entry_of[t * kTopK + s]; i >= 0)
            for (int x = 0; x < 4; x++) by_slot[x].push_back(l[x].at[i]);
        for (size_t i = 0; i < e.size(); i++)
          if (e[i].t == t)
            for (int x = 0; x < 4; x++) by_expert[x].push_back(l[x].at[i]);
        const std::vector<float> want = reduce(l[2].y, by_slot[2]), theirs = reduce(l[0].y, by_expert[0]);
        for (int x = 0; x < 4; x++) {
          CHECK(equal(reduce(l[x].y, by_slot[x]), want), "%s, slot order, row %u of %u", l[x].name, t, T);
          CHECK(equal(reduce(l[x].y, by_expert[x]), theirs), "%s, expert order, row %u of %u", l[x].name, t, T);
        }
        order_matters += !equal(want, theirs);
      }
      routes_seen += e.size();
    }
  CHECK(order_matters > rows_seen / 2, "the order of the sums shows in %u of %u rows only", order_matters, rows_seen);
  printf("ok  %u routings, %u rows, %llu routes: four layouts, one sum bit for bit in either order\n", rounds, rows_seen, (unsigned long long)routes_seen);
  printf("ok  COMPACT_SLOT's places are the ones main uses; spark.cu's order of adding would change %u of the %u rows\n", order_matters, rows_seen);
  return 0;
}

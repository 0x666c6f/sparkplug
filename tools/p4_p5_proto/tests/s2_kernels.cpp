/* s2_kernels.cpp — K08 with packed scales (k08_s2.cu) against main's K08 (k06_experts.cu), both run by the
 * emulator over the same experts, routes and activations: h, y and out must be the same bits, and the
 * KL divergence between the next-token distributions they lead to exactly 0. The scales are packed when the
 * model is loaded (spk_rt_s2_pack), or were when the artifact was written (format 22).
 *
 *     s2_kernels [--quick] [--prefill-grid]    the latter: k08_s2.cu has patches/s2-prefill-grid.patch. Only the calls
 *                                              whose grid it changes, those of more rows than a step has */
#include "harness.h"

#include "../kernels/k08_s2.cuh"
#include "../kernels/sparkplug_s2.h"

DECLARE_LAUNCHERS(s2)
extern "C" SpkStatus s2_rt_s2_pack(SpkRt*, const SpkWeight*, void*, uint32_t, SpkS2Stats*);

constexpr uint64_t kCodes = (uint64_t)kMid * kLat / 2; /* bytes of a matrix's codes */
constexpr uint32_t kSteps = SPK_MAX_ENTRIES, kWide = kSteps + 1; /* the most rows the line kernels take, the fewest the wide ones do */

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

/* The experts as records of format 22, packed here by the definition (ADR-013 §4.1, §4.2) and not by k08_s2.cuh: the
 * MXFP4 record, the S2 region behind it, zeros up to a page. */
constexpr uint64_t kStored = 3403776;
struct Stored {
  uint32_t n;
  Memory mem;
  explicit Stored(const Experts& x) : n(x.n), mem(x.n * kStored) {
    mem.fill(0);
    for (uint32_t e = 0; e < n; e++) {
      memcpy(record(e), x.mem.as() + e * kRecord[MXFP4], kRecord[MXFP4]);
      uint8_t *const words = region(e), *const bases = words + 32768, *const deltas = bases + 768;
      for (uint32_t r = 0; r < kMid; r++) {
        const uint8_t* const s = x.scales(e, 1) + r * 24;
        const uint32_t lo = *std::min_element(s, s + 24);
        uint64_t word = lo;
        for (uint32_t b = 0; b < 24; b++) word |= (uint64_t)(s[b] - lo) << (8 + 2 * b);
        if (far_row(s, 24, false)) word = 1ull << 56;
        memcpy(words + 8 * r, &word, 8);
      }
      for (uint32_t r = 0; r < kLat; r++) {
        const uint8_t* const s = x.scales(e, 2) + r * 128;
        const uint32_t lo = *std::min_element(s, s + 128);
        const bool far = far_row(s, 128, true);
        bases[r] = (uint8_t)(far ? 255 : lo);
        for (uint32_t b = 0; b < 128 && !far; b++) deltas[32 * r + b % 32] |= (uint8_t)((s[b] - lo) << (2 * (b / 32)));
      }
    }
  }
  uint8_t* record(uint32_t e) const { return mem.as() + e * kStored; }
  uint8_t* region(uint32_t e) const { return record(e) + kRecord[MXFP4]; }
  /* Overwrites the exponents of the packed rows, which a call has no use for. */
  void poison() {
    for (uint32_t e = 0; e < n; e++) {
      for (uint32_t r = 0; r < kMid; r++)
        if (region(e)[8 * r + 7] == 0) memset(record(e) + kCodes + r * 24, 0x3C, 24);
      for (uint32_t r = 0; r < kLat; r++)
        if (region(e)[32768 + r] != 255) memset(record(e) + 2 * kCodes + s2::kPlane + r * 128, 0x3C, 128);
    }
  }
  SpkWeight weight() const {
    SpkWeight w;
    memset(&w, 0, sizeof w);
    w.dev = mem.as(), w.bytes = mem.bytes(), w.format = SPK_FMT_MXFP4_S2, w.n = kMid, w.k = kLat, w.stride_bytes = kStored, w.aux = kRecord[MXFP4];
    return w;
  }
};

/* Where a call finds the S2 planes: in place of the W1 scales, in a buffer of their own, in the records. */
enum Home { IN_PLACE, BESIDE, STORED };

struct Pair {
  Experts plain, in_place, beside;
  Memory image;
  Stored stored;
  SpkS2Stats stats;
  Pair(Runtime& rt, const Experts& x) : plain(x), in_place(x), beside(x), image((uint64_t)x.n * s2::kPlane), stored(x) {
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
    for (uint32_t e = 0; e < x.n; e++) { /* one table in every home, but for the low half of a far word: its row's place in `over`, or zero */
      const uint8_t *const load = image.as() + (uint64_t)e * s2::kPlane, *const file = stored.region(e);
      for (uint32_t r = 0; r < kMid; r++) CHECK(memcmp(load + 8 * r, file + 8 * r, 8) == 0 || (load[8 * r + 7] == 1 && file[8 * r + 7] == 1), "expert %u, row %u of W1", e, r);
      CHECK(memcmp(load + s2::kBases, file + s2::kBases, s2::kOver - s2::kBases) == 0, "expert %u, W2", e);
    }
    poison(in_place, in_place.scales(0, 1), kRecord[MXFP4], false);
    poison(beside, image.as(), s2::kPlane, true);
    stored.poison();
  }
  SpkWeight weight(Home home) const {
    if (home == STORED) return stored.weight();
    SpkWeight w = (home == BESIDE ? beside : in_place).weight();
    w.aux = (uint64_t)(home == BESIDE ? image.as() : in_place.scales(0, 1));
    return w;
  }
};

static bool prefill_grid = false; /* the option */

/* One call by main, by planes made at load, and by format 22. */
static void compare(Runtime& rt, const Pair& p, const Groups& g, Rng& rng, Home at_load, const char* what) {
  Call a(p.plain, g, rng, true);
  run(rt, main_k_mxfp4_moe, a, "main");
  for (const Home home : {at_load, STORED}) {
    const char* const name = home == STORED ? "format 22" : "packed at load";
    Call b(a);
    b.args.experts = p.weight(home);
    const size_t before = emu::launches.size();
    run(rt, s2_k_mxfp4_moe, b, name);
    if (prefill_grid) { /* W1, W2 and the reduction, whose grid has a block a row */
      const uint32_t room = (uint32_t)(rt.rt.sm_count * emu::cfg.per_sm);
      CHECK(emu::launches.size() == before + 3, "%s, %s: %zu launches", what, name, emu::launches.size() - before);
      for (size_t w = 0; w < 2; w++) CHECK(emu::launches[before + w].blocks <= room, "%s, %s: W%zu has %u blocks, and the SMs hold %u at once", what, name, w + 1, emu::launches[before + w].blocks, room);
    }
    bool ok = true;
    for (size_t i = 0; i < g.routes.size(); i++) /* a slot without a route has garbage in h */
      ok = ok && memcmp(a.h.as() + g.slot_of(i) * kMid * 2ull, b.h.as() + g.slot_of(i) * kMid * 2ull, kMid * 2) == 0;
    CHECK(ok, "%s, %s: h", what, name);
    CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%s, %s", what, name);
  }
}

/* The lines of the experts' records that a call reads. */
static uint64_t lines_read(Runtime& rt, Launcher launch, const Experts& x, const SpkWeight& w, const Groups& g, Rng& rng) {
  Call c(x, g, rng, false);
  c.args.experts = w;
  emu::watches.clear();
  emu::watch("experts", w.dev, w.bytes);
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
    compare(rt, p, g, rng, (rows + rounding + kind) % 2 ? BESIDE : IN_PLACE, what);
    routes += g.routes.size();
  }
  ok("%2u rows, %3zu routes, %5.1f%% of W1's and %5.1f%% of W2's rows far: h, y and out have main's bits, packed at load and in format 22", rows, routes, 100.0 * p.stats.w1_far / (x.n * kMid),
     100.0 * p.stats.w2_far / (x.n * kLat));
}

/* A step or a prefill window, and routes of rows, slots and experts there are not, which both leave out. */
static void routes_outside(uint32_t rows) {
  Runtime rt;
  Rng rng(21);
  const Experts x(MXFP4, 6, rng, {0.1, false});
  const Pair p(rt, x);
  std::vector<Route> r = random_routes(rng, rows, 4, x.n - 3, 0, 3, true);
  add_strays(r, rows, 4, x.n);
  const Groups g(std::move(r), x.n, rows, 4);
  g.too_many();
  Call a(p.plain, g, rng, true);
  run(rt, main_k_mxfp4_moe, a, "main");
  for (const Home home : {IN_PLACE, STORED}) {
    Call b(a);
    b.args.experts = p.weight(home);
    run(rt, s2_k_mxfp4_moe, b, "S2");
    CHECK(same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%u rows, home %d", rows, (int)home);
  }
  ok("%u rows with routes of rows, slots and experts there are not: y and out have main's bits", rows);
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
  b.args.experts = p.weight(IN_PLACE);
  c.args.experts = cut.weight();
  run(rt, main_k_mxfp4_moe, a, "main");
  run(rt, s2_k_mxfp4_moe, b, "S2");
  run(rt, main_k_mxfp4_moe, c, "main on cut scales");
  const double exact = kl_of_outputs(a.out, b.out, 8), lossy = kl_of_outputs(a.out, c.out, 8);
  CHECK(exact == 0.0, "KL %g", exact);
  CHECK(lossy > 1e-9, "the KL of a lossy packing is %g: this test cannot see a difference", lossy);
  ok("KL(main | S2) = %.5f nats, exactly 0; without the far rows' own bytes it would be %.2e", exact, lossy);
}

/* What a call reads of an expert's record: main all of it, S2 58,112 bytes of scales and what far rows add. Those of W1
 * are side by side in a plane made at load; in format 22 each is where it was, and brings its line of the scale plane. */
static void bytes_read(double far, uint32_t rows) {
  Runtime rt;
  Rng rng(41);
  const Experts x(MXFP4, 6, rng, {far, false});
  const Pair p(rt, x);
  const Groups g(random_routes(rng, rows, 4, x.n, 3, 4, false), x.n, rows, 4);
  const uint64_t all = lines_read(rt, main_k_mxfp4_moe, p.plain, p.plain.weight(), g, rng);
  CHECK(all == g.groups * (kRecord[MXFP4] / 128), "main reads %llu lines of %u experts", (unsigned long long)all, g.groups);
  uint64_t want[2] = {g.groups * ((2 * kCodes + s2::kOver) / 128), g.groups * ((2 * kCodes + s2::kOver) / 128)};
  for (uint32_t i = 0; i < g.groups; i++) { /* and the lines of its far rows' own bytes */
    const uint32_t e = (uint32_t)g.mem.as<int32_t>()[1 + i];
    uint32_t w1 = 0, w2 = 0;
    std::vector<bool> line(s2::kPlane / 128);
    for (uint32_t r = 0; r < kMid; r++)
      if (far_row(p.plain.scales(e, 1) + r * 24, 24, false)) w1++, line[r * 24 / 128] = line[(r * 24 + 23) / 128] = true;
    for (uint32_t r = 0; r < kLat; r++) w2 += far_row(p.plain.scales(e, 2) + r * 128, 128, true);
    want[0] += (w1 * 24 + 127) / 128 + w2;
    want[1] += (uint64_t)std::count(line.begin(), line.end(), true) + w2;
  }
  for (const Home home : {IN_PLACE, STORED}) {
    const uint64_t some = lines_read(rt, s2_k_mxfp4_moe, p.plain, p.weight(home), g, rng);
    CHECK(some == want[home == STORED], "%s: %llu lines read, not %llu", home == STORED ? "format 22" : "packed at load", (unsigned long long)some, (unsigned long long)want[home == STORED]);
    ok("%2u rows, %2.0f%% of the rows far, %s: %llu bytes an expert, main %llu (%.2f%% less)", rows, 100 * far, home == STORED ? "format 22" : "packed at load", (unsigned long long)(some * 128 / g.groups),
       (unsigned long long)(all * 128 / g.groups), 100.0 * (double)(all - some) / (double)all);
  }
}

/* Records of format 22 that the S2 kernels are not for, off a line boundary or of another geometry, are read by the
 * scales of the MXFP4 record that each begins with: main's result, whatever the S2 region has. */
static void by_original_scales(uint32_t nm, uint32_t kl, uint32_t shift, uint32_t rows) {
  Runtime rt;
  Rng rng(71);
  const uint64_t codes = (uint64_t)nm * kl / 2, scales = (uint64_t)nm * kl / 32, record = 2 * (codes + scales), stored = (record + 8ull * nm + 33ull * kl + 4095) / 4096 * 4096;
  const uint32_t n = 3;
  Memory plain(shift + n * record), with(shift + n * stored);
  for (uint32_t e = 0; e < n; e++) {
    uint8_t* const rec = plain.as() + shift + e * record;
    for (uint64_t i = 0; i < record; i++) rec[i] = (uint8_t)rng.next();
    for (uint32_t r = 0; r < nm; r++) random_exponents(rng, rec + codes + r * (kl / 32), kl / 32, {0.15, false});
    for (uint32_t r = 0; r < kl; r++) random_exponents(rng, rec + 2 * codes + scales + r * (nm / 32), nm / 32, {0.15, false});
    memcpy(with.as() + shift + e * stored, rec, record);
  }
  const Groups g(random_routes(rng, rows, 4, n, 1, n, true), n, rows, 4);
  const Experts none(MXFP4, 1, rng);
  Call a(none, g, rng, true);
  SpkWeight& w = a.args.experts;
  w.dev = plain.as() + shift, w.bytes = n * record, w.n = nm, w.k = kl, w.stride_bytes = record;
  Call b(a);
  SpkWeight& v = b.args.experts;
  v.dev = with.as() + shift, v.bytes = n * stored, v.stride_bytes = stored, v.format = SPK_FMT_MXFP4_S2, v.aux = record;
  run(rt, main_k_mxfp4_moe, a, "main");
  run(rt, s2_k_mxfp4_moe, b, "format 22");
  CHECK(same(a.h, b.h, a.h.bytes(), "h") && same(a.y, b.y, a.y.bytes(), "y") && same(a.out, b.out, a.out.bytes(), "out"), "%u rows, [%u, %u], %u bytes off a line", rows, nm, kl, shift);
  ok("%2u rows, format 22, experts [%u, %u] %u bytes off a line: h, y and out have main's bits", rows, nm, kl, shift);
}

/* What says it is a tensor of format 22 and is not laid out as one is an error, before anything is written. So are
 * planes made at load that lie off a line, or are for experts of another shape than the kernels'. */
static void not_format_22() {
  Runtime rt;
  Rng rng(81);
  const Pair p(rt, Experts(MXFP4, 2, rng));
  const SpkWeight good = p.weight(STORED);
  for (uint32_t rows : {3u, kWide}) {
    const Groups g(random_routes(rng, rows, 2, 2, 1, 2, false), 2, rows, 2);
    Call a(p.plain, g, rng, false);
    for (const uint64_t aux : {(uint64_t)0, good.aux - 128, good.aux + 128, good.aux + 4, (uint64_t)p.stored.region(0)}) {
      a.args.experts = good, a.args.experts.aux = aux;
      refused(rt, s2_k_mxfp4_moe, a, "an S2 region in another place", "the S2 region of a record is at");
    }
    for (const uint64_t stride : {kRecord[MXFP4], kStored - 4096, kStored + 4096}) {
      a.args.experts = good, a.args.experts.stride_bytes = stride;
      refused(rt, s2_k_mxfp4_moe, a, "records of another size", "record size");
    }
    a.args.experts = good, a.args.experts.bytes -= 4096;
    refused(rt, s2_k_mxfp4_moe, a, "a part of a record", "record size");
    a.args.experts = good, a.args.experts.format = SPK_FMT_MXFP4, a.args.experts.aux = 0;
    refused(rt, s2_k_mxfp4_moe, a, "format 22 that says it is MXFP4", "record size");
    a.args.experts = good;
    refused(rt, s2_k_w25_prefill, a, "K07 with format 22", "expert format 22");
    refused(rt, main_k_mxfp4_moe, a, "main's K08 with format 22", "expert format 22");
    a.args.experts = p.weight(BESIDE), a.args.experts.aux += 64;
    refused(rt, s2_k_mxfp4_moe, a, "S2 planes off a line", "not line-aligned");
    a.args.experts = p.weight(BESIDE), a.args.experts.dev = p.beside.mem.as() + 64, a.args.experts.bytes = kRecord[MXFP4];
    refused(rt, s2_k_mxfp4_moe, a, "experts off a line", "not line-aligned");
    a.args.experts = p.weight(BESIDE), a.args.experts.n = kMid / 2, a.args.experts.stride_bytes /= 2;
    refused(rt, s2_k_mxfp4_moe, a, "S2 planes for experts of another shape", "have no S2 planes");
  }
  ok("a tensor of format 22 with another offset, stride or size is refused, and so are S2 planes off a line or for experts of another shape, before anything is written");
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

/* An exponent that does not read back as it was: a byte of the second plane changes between the packing and its check.
 * The call says so and leaves the experts alone. */
static void changed_exponents() {
  Runtime rt;
  Rng rng(52);
  const Experts x(MXFP4, 2, rng, {0.15, false});
  const Experts y(x);
  const SpkWeight w = y.weight();
  Memory image(2ull * s2::kPlane);
  SpkS2Stats st;
  CHECK(s2_rt_s2_pack(&rt.rt, &w, image.as(), 0, &st) == SPK_OK && st.usable, "%s", rt.rt.err);
  uint8_t* const plane = image.as() + s2::kPlane;
  uint32_t near1 = 0, far1 = 0, near2 = 0;
  while (plane[8 * near1 + 7] != 0) near1++;
  while (plane[8 * far1 + 7] == 0) far1++;
  while (plane[s2::kBases + near2] == 255) near2++;
  const uint32_t place = *(const uint32_t*)(plane + 8 * far1);
  const struct { const char* what; uint32_t at; } bytes[] = {
      {"the base of a row of W1", 8 * near1}, {"its deltas", 8 * near1 + 3}, {"the place of a far row", 8 * far1}, {"its exponents", s2::kOver + place * 24 + 5},
      {"the base of a row of W2", s2::kBases + near2}, {"its deltas", s2::kDeltas + 32 * near2 + 9},
  };
  for (const auto& b : bytes) {
    uint32_t launch = 0;
    emu::before_launch = [&] { plane[b.at] ^= launch++ == 1; };
    const SpkStatus s = s2_rt_s2_pack(&rt.rt, &w, image.as(), 1, &st);
    emu::before_launch = nullptr;
    CHECK(s == SPK_OK && launch == 2 && st.changed != 0 && !st.usable, "%s: %u launches, %u exponents changed, usable %u", b.what, launch, st.changed, st.usable);
    CHECK(memcmp(x.mem.as(), y.mem.as(), x.mem.bytes()) == 0, "%s: a wrong packing was installed", b.what);
  }
  ok("a packing that has changed, in any of its six parts, is seen: not usable, and nothing is installed");
}

/* With packed scales too, a call whose h has too little room is an error, for either kind of kernel. */
static void too_little_room() {
  Runtime rt;
  Rng rng(61);
  const Experts x(MXFP4, 4, rng, {0.1, false});
  const Pair p(rt, x);
  for (uint32_t rows : {3u, kWide})
    for (const Home home : {IN_PLACE, STORED}) {
      const Groups g(random_routes(rng, rows, 4, x.n, 1, x.n, false), x.n, rows, 4);
      Call a(p.plain, g, rng, false);
      a.args.experts = p.weight(home);
      a.args.chunk_rows = rows - 1;
      refused(rt, s2_k_mxfp4_moe, a, "K08 with packed scales");
    }
  ok("K08 with packed scales refuses a call whose h has too little room, before it writes");
}

int main(int argc, char** argv) {
  const std::vector<bool> has = options(argc, argv, {"--quick", "--prefill-grid"});
  const bool quick = has[0];
  prefill_grid = has[1];
  std::vector<std::function<void()>> parts = {too_little_room, not_format_22, [] { by_original_scales(kMid, kLat, 64, 3); }, [] { by_original_scales(2048, 256, 0, 3); }};
  if (prefill_grid) {
    parts = {[] { windows(0, kWide, 6); }};
    if (!quick)
      for (uint32_t kind = 1; kind < 3; kind++) parts.push_back([=] { windows(kind, 24, 6); });
    if (!quick) parts.push_back([] { routes_outside(70); });
  } else if (quick) {
    for (uint32_t rows : {1u, 3u, kWide}) parts.push_back([=] { windows(0, rows, 6); });
    parts.push_back([] { routes_outside(3); });
  } else {
    for (uint32_t kind = 0; kind < 3; kind++)
      for (uint32_t rows : {1u, 2u, 3u, 4u, 8u, kSteps, kWide, 24u}) parts.push_back([=] { windows(kind, rows, 10); });
    for (uint32_t rows : {3u, 70u}) parts.push_back([=] { routes_outside(rows); });
    parts.push_back(kl);
    for (double far : {0.0, 0.15})
      for (uint32_t rows : {3u, kWide}) parts.push_back([=] { bytes_read(far, rows); });
    parts.push_back(too_many_far);
    parts.push_back(changed_exponents);
    parts.push_back([] { by_original_scales(kMid, kLat, 4, kWide); });
    parts.push_back([] { by_original_scales(2048, 256, 0, kWide); });
  }
  parallel(parts);
  return 0;
}

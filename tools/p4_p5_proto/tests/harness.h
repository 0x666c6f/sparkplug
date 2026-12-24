/* harness.h — what the tests share: guarded buffers, random experts, routes and activations, a runtime
 * record for the launchers, and a plain implementation of the experts to hold the emulator against. */
#ifndef P4P5_HARNESS_H
#define P4P5_HARNESS_H

#include "cuda_emu.h"

#include <stdio.h>
#include <stdlib.h>

#include <string>

#include "rt_internal.h"

constexpr uint32_t kMid = 4096, kLat = 768;

#define CHECK(cond, ...)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      printf("FAILED %s:%d: %s — ", __FILE__, __LINE__, #cond);              \
      printf(__VA_ARGS__);                                                   \
      printf("\n");                                                          \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t x = s;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)((next() >> 32) * n >> 32); }
  double unit() { return (double)(next() >> 11) * 0x1p-53; }
};

/* Memory on a page of its own, garbage to begin with, between two guards: one ends where it begins, and one begins
 * where it ends, to the byte. Each is longer than what a kernel writes in one go, a row of h. */
class Memory {
 public:
  explicit Memory(size_t bytes) : bytes_(bytes), all_(2 * kGuard + (bytes + 4095) / 4096 * 4096), base_((uint8_t*)aligned_alloc(4096, all_)) {
    CHECK(base_, "no memory for a buffer of %zu bytes", bytes_);
    memset(base_, kMark, kGuard);
    memset(base_ + kGuard + bytes_, kMark, all_ - kGuard - bytes_);
    fill(0xC5);
  }
  Memory(const Memory&) = delete;
  ~Memory() {
    for (size_t i = 0; i < all_; i++) {
      if (i == kGuard) i += bytes_;
      CHECK(base_[i] == kMark, "something wrote byte %td of a buffer of %zu", (ptrdiff_t)i - (ptrdiff_t)kGuard, bytes_);
    }
    free(base_);
  }
  void fill(int byte) { memset(base_ + kGuard, byte, bytes_); }
  template <class T = uint8_t>
  T* as() const { return (T*)(base_ + kGuard); }
  size_t bytes() const { return bytes_; }

 private:
  static constexpr size_t kGuard = 16384;
  static constexpr uint8_t kMark = 0xA7;
  size_t bytes_, all_;
  uint8_t* base_;
};

/* What spk_rt_create would make, as far as the expert launchers look at it. `next`: the four work queues of K06,
 * then the state of K07's ring (SPK_EXPERT_RING_BYTES, patches/p4-ring-hook.patch). */
struct Runtime {
  SpkRt rt;
  Memory next, probe;
  Runtime() : next(4 * SPK_EXPERT_NEXT_BYTES + 256), probe(16) {
    memset(&rt, 0, sizeof rt);
    next.fill(0);
    rt.expert_next = next.as();
    rt.probe_out = probe.as<unsigned long long>();
    rt.sm_count = 3;
    rt.pdl = 1;
  }
};

struct Route { uint32_t token, expert, slot; float weight; };

/* A Groups record as K05 writes it: experts in increasing order, the routes of each by (token, slot). */
struct Groups {
  std::vector<Route> routes; /* in the record's order: entry i is routes[i] */
  uint32_t rows, top_k, n_experts, groups = 0, most = 0;
  Memory mem;
  Groups(std::vector<Route> r, uint32_t n_experts, uint32_t rows, uint32_t top_k);
  uint32_t slot_of(size_t entry) const { return routes[entry].token * top_k + routes[entry].slot; }
  /* The record says there are more groups than there are. Those past the last are garbage: the first of them names an
   * expert there is, with a count below zero, and behind the last route is one that a kernel would take. */
  void too_many() const;
};

/* Every row draws between `least` and `most` experts of the first `pool`, no more than top_k; they take its first
 * slots, as the router leaves them, or (`scattered`) any. */
std::vector<Route> random_routes(Rng& rng, uint32_t rows, uint32_t top_k, uint32_t pool, uint32_t least, uint32_t most, bool scattered);
/* Five routes that K05 never writes and that every kernel leaves out: of two rows, of a slot and of two experts there
 * are not. The last three experts must have none: no kernel looks at more groups than there are experts, and that is
 * room for the strays' two and for one of `too_many`. */
void add_strays(std::vector<Route>& routes, uint32_t rows, uint32_t top_k, uint32_t n_experts);

enum Format { W25, MXFP4 };
constexpr uint64_t kRecord[2] = {1769472, 3342336};
constexpr uint64_t kSignMask = 0x8777788878887888ull; /* sparkplug-core layouts::W25_SIGN_MASK */

/* How the exponents of MXFP4 experts are spread. A share of `far` rows spans more than 3; with `odd`, rows
 * of 255 (NaN), of 0, and rows that end at either end of the byte appear too. */
struct Spread { double far = 0.15; bool odd = false; };

struct Experts {
  Format format;
  uint32_t n;
  Memory mem;
  Experts(Format f, uint32_t n, Rng& rng, Spread spread = {});
  Experts(const Experts& o) : format(o.format), n(o.n), mem(o.mem.bytes()) { memcpy(mem.as(), o.mem.as(), o.mem.bytes()); }
  SpkWeight weight() const;
  uint8_t* scales(uint32_t e, int matrix) const; /* matrix 1 or 2 */
};
void random_exponents(Rng& rng, uint8_t* row, uint32_t groups, const Spread& s);

/* One call's buffers and arguments. `wide`: activations of sizes 2^-14 … 2^2, whose sums show their order. */
struct Call {
  uint32_t rows, top_k;
  Memory a, h, y, out, norm;
  SpkExpertArgs args;
  Call(const Experts& e, const Groups& g, Rng& rng, bool wide);
  Call(const Call& o); /* the same input, scratch of its own */
  void scribble() { h.fill(0xC5), y.fill(0xC5), out.fill(0xC5); }
};

/* h, y, out by the definition (FP32 sums in the order of the columns). */
void reference(const Experts& e, const Groups& g, const Call& c, std::vector<float>& y, std::vector<float>& out);
/* Bits of BF16 rows as FP32. */
std::vector<float> values(const Memory& bf16, size_t n);
/* KL(p ‖ q) in nats of the next-token distributions two outputs give through one fixed random head. */
double kl_of_outputs(const Memory& p, const Memory& q, uint32_t rows);

/* The launchers under test: one set of names per source tree (proto.py renames them at compile time). */
#define DECLARE_LAUNCHERS(tree)                                                  \
  extern "C" SpkStatus tree##_k_w25_decode(SpkRt*, const SpkExpertArgs*);  \
  extern "C" SpkStatus tree##_k_w25_prefill(SpkRt*, const SpkExpertArgs*); \
  extern "C" SpkStatus tree##_k_mxfp4_moe(SpkRt*, const SpkExpertArgs*);
DECLARE_LAUNCHERS(main)
typedef SpkStatus (*Launcher)(SpkRt*, const SpkExpertArgs*);

/* Runs a launcher on a call whose `out` is garbage; anything but SPK_OK, a work queue in a state the next call cannot
 * use, or a write of less or more of `out` than the call's rows, ends the test. */
void run(Runtime& rt, Launcher launch, Call& c, const char* what);

/* A call that cannot be right must be an error that says `why`, before anything is written. One whose h has too little
 * room (`chunk_rows`) would write behind h. */
void refused(Runtime& rt, Launcher launch, Call& c, const char* what, const char* why = "room");

/* Whether two buffers hold the same bits; otherwise says where they part. */
bool same(const Memory& a, const Memory& b, size_t bytes, const char* what);

void ok(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

/* Which of the options `known` the command line has. Anything else on it is an error. */
std::vector<bool> options(int argc, char** argv, const std::vector<const char*>& known);

/* How `body` ends in a process of its own, as wait() tells it, and what it says on both of its outputs. */
struct End { int status; std::string said; };
End end_of(const std::function<void()>& body);

/* Runs the parts of a test, which share nothing, in processes of their own, a few at a time (P4P5_JOBS); a part
 * that fails, or that computes for ten minutes (blocks that wait for each other never stop), fails the test. */
void parallel(const std::vector<std::function<void()>>& parts);
#endif

/* s2_exhaustive.cpp — the S2 packing of k08_s2.cuh over everything it can meet (no emulator, no kernels).
 *
 * A row is packed or it is far, and that depends on its least and greatest exponent alone; a packed row stores
 * the least one and two bits a group, each in bits of its own. So the packing is right for every row if
 *   1. the decision is right for all 32,896 pairs (least, greatest), wherever in the row they stand, and
 *   2. every group reads back for all of its deltas, at every base, whatever its neighbours hold (the two
 *      extremes: all 0 and all 3).
 * Both are run through every way the kernels read a scale. Random rows follow.
 *
 *     s2_exhaustive [ROWS_OUT PACKED_OUT]    also writes random rows and their packed form, for the comparison
 *                                            with ADR-013's own code (s2_cross.rs)                          */
#include "../kernels/k08_s2.cuh"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

using namespace s2;

#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      printf("FAILED %s:%d: %s — ", __FILE__, __LINE__, #cond); \
      printf(__VA_ARGS__);                                      \
      printf("\n");                                             \
      exit(1);                                                  \
    }                                                           \
  } while (0)

static uint64_t rng_state = 7;
static uint32_t below(uint32_t n) {
  rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)((rng_state >> 33) * n >> 31);
}

struct Row1 { alignas(8) uint8_t e[kG1]; };
struct Row2 { alignas(16) uint8_t e[kG2]; };

/* Packs a row, checks the decision, and reads every group back in each of the kernels' ways. Returns whether
 * the row was packed. */
static bool check1(const Row1& r, uint64_t& word) {
  uint32_t e[kG1 / 4];
  memcpy(e, r.e, sizeof e);
  const uint32_t lo = *std::min_element(r.e, r.e + kG1), hi = *std::max_element(r.e, r.e + kG1);
  word = 1ull << 56;
  const bool packed = pack_w1(word, e);
  CHECK(packed == (hi - lo <= 3u), "W1 row of %u … %u", lo, hi);
  if (!packed) return false;
  CHECK(word >> 56 == 0 && !((uint32_t)(word >> 32) & kFar), "W1 row of %u … %u looks far", lo, hi);
  const uint32_t w0 = (uint32_t)word, w1 = (uint32_t)(word >> 32);
  const uint64_t d = w1_deltas(w0, w1);
  for (uint32_t g = 0; g < kG1; g++) CHECK((w0 & 255u) + ((uint32_t)(d >> (2u * g)) & 3u) == r.e[g], "W1 group %u of %u … %u (k_s2_wide)", g, lo, hi);
  for (uint32_t q = 0; q < 8u; q++) {
    const uint32_t three = w1_three(w0, w1, q);
    for (uint32_t l = 0; l < 3u; l++) CHECK(((three >> (8u * l)) & 255u) == r.e[8u * l + q], "W1 group %u of %u … %u (k_s2_line)", 8u * l + q, lo, hi);
  }
  return true;
}
static bool check2(const Row2& r, uint32_t& base, uint32_t d[8]) {
  uint32_t e[kG2 / 4];
  memcpy(e, r.e, sizeof e);
  const uint32_t lo = *std::min_element(r.e, r.e + kG2), hi = *std::max_element(r.e, r.e + kG2);
  const bool packed = pack_w2(base, d, e);
  CHECK(packed == (hi - lo <= 3u && lo != 255u), "W2 row of %u … %u", lo, hi);
  if (!packed) return false;
  CHECK(base != kFarBase, "W2 row of %u … %u looks far", lo, hi);
  for (uint32_t part = 0; part < 4u; part++) {
    const uint64_t dq = w2_deltas(d, part);
    for (uint32_t i = 0; i < 32u; i++) CHECK(base + ((uint32_t)(dq >> (2u * i)) & 3u) == r.e[32u * part + i], "W2 group %u of %u … %u (k_s2_wide)", 32u * part + i, lo, hi);
  }
  for (uint32_t q = 0; q < 8u; q++) {
    uint32_t own = 0;
    for (uint32_t i = 0; i < 4u; i++) own = w2_own(own, d[2u * i + (q >> 2)], q, i);
    for (uint32_t l = 0; l < 16u; l++) CHECK(base + w2_delta(own, l) == r.e[8u * l + q], "W2 group %u of %u … %u (k_s2_line)", 8u * l + q, lo, hi);
  }
  return true;
}

int main(int argc, char** argv) {
  CHECK(argc == 1 || argc == 3, "%d arguments: s2_exhaustive [ROWS_OUT PACKED_OUT]", argc - 1);
  uint64_t rows = 0, packed = 0, word;
  uint32_t base, d[8];

  /* 1. All (least, greatest). W1: at every ordered pair of places. W2: at every pair for the spans around the
   *    limit, at eight random pairs for all others. */
  for (uint32_t lo = 0; lo < 256u; lo++)
    for (uint32_t hi = lo; hi < 256u; hi++)
      for (uint32_t i = 0; i < kG1; i++)
        for (uint32_t j = 0; j < kG1; j++) {
          if (i == j && lo != hi) continue;
          Row1 r;
          memset(r.e, (int)((i ^ j) & 1u ? lo : hi), kG1);
          r.e[i] = (uint8_t)lo, r.e[j] = (uint8_t)hi;
          rows++, packed += check1(r, word);
        }
  printf("ok  W1: the decision for all 32,896 (least, greatest) at all places: %llu rows, %llu packed\n", (unsigned long long)rows, (unsigned long long)packed);
  rows = packed = 0;
  for (uint32_t lo = 0; lo < 256u; lo++)
    for (uint32_t hi = lo; hi < 256u; hi++) {
      const bool all = hi - lo == 3u || hi - lo == 4u;
      for (uint32_t n = 0; n < (all ? kG2 * kG2 : 8u); n++) {
        const uint32_t i = all ? n / kG2 : below(kG2), j = all ? n % kG2 : below(kG2);
        if (i == j && lo != hi) continue;
        Row2 r;
        memset(r.e, (int)((i ^ j) & 1u ? lo : hi), kG2);
        r.e[i] = (uint8_t)lo, r.e[j] = (uint8_t)hi;
        rows++, packed += check2(r, base, d);
      }
    }
  printf("ok  W2: the decision for all 32,896 (least, greatest), spans 3 and 4 at all places: %llu rows, %llu packed\n", (unsigned long long)rows, (unsigned long long)packed);

  /* 2. Every group, base and delta between neighbours of all 0 and all 3. */
  rows = 0;
  for (uint32_t lo = 0; lo < 256u; lo++)
    for (uint32_t delta = 0; delta < 4u && lo + delta < 256u; delta++)
      for (uint32_t around = 0; around < 4u && lo + around < 256u; around += 3u) {
        for (uint32_t g = 0; g < kG1; g++) {
          Row1 r;
          memset(r.e, (int)(lo + around), kG1);
          r.e[g] = (uint8_t)(lo + delta);
          rows++;
          CHECK(check1(r, word), "W1 group %u: a row within 3 is far", g);
        }
        for (uint32_t g = 0; g < kG2; g++) {
          Row2 r;
          memset(r.e, (int)(lo + around), kG2);
          r.e[g] = (uint8_t)(lo + delta);
          rows++;
          CHECK(check2(r, base, d) == (std::min(lo + around, lo + delta) != 255u), "W2 group %u", g);
        }
      }
  printf("ok  every delta of every group at every base, between neighbours of 0 and of 3: %llu rows\n", (unsigned long long)rows);

  /* A packed exponent is the checkpoint's byte, so its scale is the same number. What the kernels make of the
   * byte is E8M0's value (OCP MX v1.0): 2^(e − 127), NaN for 255. A power of two scales an FP32 exactly unless
   * the product leaves the normal range, so a fused multiply-add and a rounded product agree. */
  uint32_t exact = 0;
  for (uint32_t e = 0; e < 256u; e++) {
    const uint32_t bits = e == 255u ? 0x7FC00000u : e ? e << 23 : 0x00400000u;
    float v;
    memcpy(&v, &bits, 4);
    CHECK(e == 255u ? std::isnan(v) : v == (float)exp2((double)e - 127.0), "the value of exponent %u", e);
    if (e >= 87u && e <= 167u) /* 2^±40, group sums of magnitude 2^±40 */
      for (uint32_t n = 0; n < 4096u; n++, exact++) {
        const float x = (float)((below(1u << 24) + (1u << 24)) * exp2((double)below(81) - 64.0)) * (below(2) ? 1.0f : -1.0f);
        const float acc = (float)((below(1u << 24) + 1u) * exp2((double)below(41) - 64.0));
        const float p = v * x;
        CHECK((double)p == (double)v * x && fmaf(v, x, acc) == p + acc, "scale %u times %a", e, x);
      }
  }
  printf("ok  the value of all 256 exponents; %u products with a scale are exact, fused or not\n", exact);

  /* Random rows, most of them within a few binades. */
  FILE* const fr = argc > 2 ? fopen(argv[1], "wb") : nullptr;
  FILE* const fp = argc > 2 ? fopen(argv[2], "wb") : nullptr;
  CHECK(argc <= 2 || (fr && fp), "cannot write %s and %s", argv[1], argv[2]);
  uint32_t far = 0;
  const uint32_t n_random = 200000;
  for (uint32_t n = 0; n < n_random; n++) {
    const uint32_t span = below(4) ? below(4) : below(3) ? 4u + below(4) : below(256), lo = below(256u - span);
    Row1 a;
    Row2 b;
    for (uint8_t& v : a.e) v = (uint8_t)(lo + below(span + 1u));
    for (uint8_t& v : b.e) v = (uint8_t)(lo + below(span + 1u));
    const bool one = check1(a, word), two = check2(b, base, d);
    far += !one + !two;
    if (!two) base = kFarBase, memset(d, 0, sizeof d);
    if (fr) {
      const uint8_t b8 = (uint8_t)base;
      const bool wrote = fwrite(a.e, kG1, 1, fr) == 1 && fwrite(b.e, kG2, 1, fr) == 1 && fwrite(&word, 8, 1, fp) == 1 && fwrite(&b8, 1, 1, fp) == 1 && fwrite(d, 32, 1, fp) == 1;
      CHECK(wrote, "a short write");
    }
  }
  if (fr) CHECK(fclose(fr) == 0 && fclose(fp) == 0, "a short write");
  CHECK(far > n_random / 10 && far < n_random, "%u far rows are not a mixture", far);
  printf("ok  %u random rows of each matrix, %u of them far\n", n_random, far);
  return 0;
}

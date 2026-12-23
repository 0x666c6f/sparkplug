/* scales.cpp — the scales of a format 22 record as K08's kernels for packed scales take them from it, on the
 * host: the functions are those of kernels/k08_s2.cuh, called as k_s2_line and k_s2_wide (kernels/k08_s2.cu)
 * call them, for every lane. ../mxfp4_s2.rs compares what comes out with ADR-013's packing. */
#include "k08_s2.cuh"

#include <string.h>

using namespace s2;

namespace {

uint32_t word_at(const uint8_t* p, uint32_t i) {
  uint32_t w;
  memcpy(&w, p + 4u * i, sizeof w);
  return w;
}

/* The scale plane of W2, which has its far rows. */
const uint8_t* w2_scales(const uint8_t* record) { return record + kRecord - kPlane; }

}  // namespace

extern "C" {

/* Both functions: the exponents of W1 [4096, 24] and of W2 [768, 128]. */

/* k_s2_line: a quad has groups 8l + q of a row, l counting the row's code lines. */
void s2_line_exponents(const uint8_t* record, uint8_t* w1, uint8_t* w2) {
  const uint8_t* const plane = record + kRecord;
  for (uint32_t r = 0; r < kMid; r++) {
    const uint32_t lo = word_at(plane, 2u * r), hi = word_at(plane, 2u * r + 1u);
    for (uint32_t q = 0; q < 8u; q++) {
      const uint8_t* const o = w1_far<true>(plane, r, lo) + q;
      const uint32_t ex = hi & kFar ? (uint32_t)o[0] | (uint32_t)o[8] << 8 | (uint32_t)o[16] << 16 : w1_three(lo, hi, q);
      for (uint32_t l = 0; l < kG1 / 8u; l++) w1[r * kG1 + 8u * l + q] = (uint8_t)(ex >> (8u * l));
    }
  }
  for (uint32_t r = 0; r < kLat; r++) {
    const uint32_t base = plane[kBases + r];
    for (uint32_t q = 0; q < 8u; q++) {
      uint32_t own = 0u;
      for (uint32_t i = 0; i < 4u; i++) own = w2_own(own, word_at(plane + kDeltas, 8u * r + 2u * i + (q >> 2)), q, i);
      for (uint32_t l = 0; l < kG2 / 8u; l++) {
        const uint32_t g = r * kG2 + 8u * l + q;
        w2[g] = base == kFarBase ? w2_scales(record)[g] : (uint8_t)(base + w2_delta(own, l));
      }
    }
  }
}

/* k_s2_wide: a warp has a whole row of W1, or a quarter of a row of W2, and its lanes the same exponent. */
void s2_wide_exponents(const uint8_t* record, uint8_t* w1, uint8_t* w2) {
  const uint8_t* const plane = record + kRecord;
  for (uint32_t r = 0; r < kMid; r++) {
    const uint32_t lo = word_at(plane, 2u * r), hi = word_at(plane, 2u * r + 1u);
    const uint64_t deltas = w1_deltas(lo, hi);
    for (uint32_t g = 0; g < kG1; g++) {
      w1[r * kG1 + g] = hi & kFar ? w1_far<true>(plane, r, lo)[g] : (uint8_t)((lo & 255u) + ((uint32_t)(deltas >> (2u * g)) & 3u));
    }
  }
  for (uint32_t r = 0; r < kLat; r++) {
    const uint32_t base = plane[kBases + r];
    uint32_t d[8];
    for (uint32_t i = 0; i < 8u; i++) d[i] = word_at(plane + kDeltas, 8u * r + i);
    for (uint32_t part = 0; part < 4u; part++) {
      const uint64_t deltas = w2_deltas(d, part);
      for (uint32_t i = 0; i < 32u; i++) {
        const uint32_t g = r * kG2 + 32u * part + i;
        w2[g] = base == kFarBase ? w2_scales(record)[g] : (uint8_t)(base + ((uint32_t)(deltas >> (2u * i)) & 3u));
      }
    }
  }
}

/* What the kernels multiply with for an exponent, as bits. */
uint32_t s2_scale_bits(uint32_t e) { return scale_bits(e); }

/* The kernels' own packing (--packed-scales) of a row: false for a far one. */
bool s2_pack_w1(const uint8_t* row, uint64_t* word) {
  uint32_t e[kG1 / 4u];
  memcpy(e, row, sizeof e);
  return pack_w1(*word, e);
}
bool s2_pack_w2(const uint8_t* row, uint32_t* base, uint8_t* deltas) {
  uint32_t e[kG2 / 4u], d[8];
  memcpy(e, row, sizeof e);
  if (!pack_w2(*base, d, e)) return false;
  memcpy(deltas, d, sizeof d);
  return true;
}

/* Where the kernels look: the size of the MXFP4 record, then from there the bases, the deltas and the end of
 * the region, and back to W1's scales. */
void s2_offsets(uint32_t at[5]) {
  const uint32_t v[5] = {kRecord, kBases, kDeltas, kOver, kBack};
  memcpy(at, v, sizeof v);
}

}  // extern "C"

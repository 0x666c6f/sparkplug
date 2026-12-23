/* SPDX-License-Identifier: Apache-2.0 AND MIT
 *
 * Derived in part from spark.cu (https://github.com/andginja/spark.cu): the packed scales of MXFP4 experts.
 * Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE. */

/* k08_s2.cuh — MXFP4-S2: the scales of an MXFP4 expert as a base and 2-bit deltas a row (ADR-013 §4).
 *
 * An MXFP4 row has an E8M0 exponent, a byte, per 32 columns: 24 a row of W1 [4096, 768], 128 a row of
 * W2 [768, 4096], 98,304 bytes either way. Where a row's exponents lie within 3 of its least one, that
 * minimum and two bits a group say the same. Where they do not, the row is "far" and its original bytes
 * are read. Either way a weight is scaled by the exponent the checkpoint has.
 *
 * The S2 plane of a record, as large as the W1 scale plane it takes the place of:
 *
 *       0  words    u64 [4096]     W1: bits 0–7 the minimum, bits 8 + 2g, 9 + 2g the delta of group g;
 *                                  bit 56 alone: far, and the low half is the row's place in `over`
 *  32,768  bases    u8 [768]       W2: the minimum; 255: far, the exponents are in the W2 scale plane, which
 *                                  stays as it is
 *  33,536  deltas   u8 [768, 32]   W2: byte l has the deltas of groups l, l + 32, l + 64, l + 96, lowest bits
 *                                  first; zero in a far row
 *  58,112  over     u8 [1674, 24]  the exponents of W1's far rows, in the order of the rows
 *
 * The first 58,112 bytes are the table of ADR-013 and of spark.cu v7 (`pack_mxfp4_s2_w1_kernel`,
 * `pack_mxfp4_s2_w2_kernel`; MIT, © 2026 André Ginja) but for the low half of a far word, which is zero
 * there.
 *
 * A record of format 22 (SPK_FMT_MXFP4_S2; ADR-013 §4.2) has that table behind a whole MXFP4 record, at byte
 * 3,342,336, and no `over`: W1's scale plane is still there, so a far row of W1 is read from it, like one of W2.
 *
 * The functions are plain C++ too: tests/mxfp4_s2.rs and tools/p4_p5_proto/tests/s2_exhaustive.cpp run them on
 * the CPU. */
#ifndef SPARKPLUG_K08_S2_CUH
#define SPARKPLUG_K08_S2_CUH
#include <stdint.h>

#if !defined(__CUDACC__) && !defined(__host__)
#define __host__
#define __device__
#endif

namespace s2 {

constexpr uint32_t kMid = 4096, kLat = 768;            /* the geometry: W1 [kMid, kLat], W2 [kLat, kMid] */
constexpr uint32_t kG1 = kLat / 32u, kG2 = kMid / 32u; /* scale groups of a row of W1, of W2 */
constexpr uint32_t kPlane = kMid * kG1;                /* bytes of either scale plane, and of the S2 plane */
constexpr uint32_t kBases = 8u * kMid, kDeltas = kBases + kLat, kOver = kDeltas + 32u * kLat;
constexpr uint32_t kOverRows = (kPlane - kOver) / kG1; /* far rows of W1 a record has room for */
constexpr uint32_t kCodes = kMid * kLat / 2u;          /* bytes of the codes of W1, of W2 */
constexpr uint32_t kRecord = 2u * (kCodes + kPlane);   /* an MXFP4 record: W1's codes and scales, W2's codes and scales */
constexpr uint32_t kBack = kRecord - kCodes;           /* format 22: from a record's S2 region back to W1's scales */
constexpr uint32_t kSpan = 3u;
constexpr uint32_t kFar = 1u << 24;                    /* the high half of a far row's word */
constexpr uint32_t kFarBase = 255u;
static_assert(kPlane == kLat * kG2 && kOver == 58112u && kOverRows == 1674u, "the S2 plane takes the place of a scale plane");
static_assert(kRecord == 3342336u && kBack == 1769472u, "the record of ADR-013 §4.2");

/* Four values below 4, a byte each, as one byte. */
__host__ __device__ inline uint32_t squeeze(uint32_t x) { return (x | x >> 6 | x >> 12 | x >> 18) & 255u; }

/* Whether the 4n exponents of `e` lie within kSpan of the least, `lo`. */
__host__ __device__ inline bool near(uint32_t& lo, const uint32_t* e, uint32_t n) {
  uint32_t hi = 0u;
  lo = 255u;
  for (uint32_t i = 0; i < 4u * n; i++) {
    const uint32_t v = (e[i / 4u] >> (8u * (i % 4u))) & 255u;
    lo = v < lo ? v : lo;
    hi = v > hi ? v : hi;
  }
  return hi - lo <= kSpan;
}

/* The word of a W1 row from its 24 exponents; false for a far row. */
__host__ __device__ inline bool pack_w1(uint64_t& word, const uint32_t e[kG1 / 4u]) {
  uint32_t lo;
  if (!near(lo, e, kG1 / 4u)) return false;
  word = lo;
  for (uint32_t i = 0; i < kG1 / 4u; i++) word |= (uint64_t)squeeze(e[i] - lo * 0x01010101u) << (8u + 8u * i);
  return true;
}

/* The base and the 32 delta bytes of a W2 row from its 128 exponents; false for a far row. A row of
 * nothing but 255 counts as one: its minimum would read as the mark. */
__host__ __device__ inline bool pack_w2(uint32_t& base, uint32_t d[8], const uint32_t e[kG2 / 4u]) {
  if (!near(base, e, kG2 / 4u) || base == kFarBase) return false;
  const uint32_t lo = base * 0x01010101u;
  for (uint32_t i = 0; i < 8u; i++) d[i] = (e[i] - lo) | (e[i + 8u] - lo) << 2 | (e[i + 16u] - lo) << 4 | (e[i + 24u] - lo) << 6;
  return true;
}

/* The bits of the FP32 number that an exponent stands for: 2^(e - 127), and a NaN for 255 (E8M0). */
__host__ __device__ inline uint32_t scale_bits(uint32_t e) { return e == 255u ? 0x7FC00000u : e ? e << 23 : 0x00400000u; }

/* The deltas of a W1 row, group g in bits 2g, 2g + 1. */
__host__ __device__ inline uint64_t w1_deltas(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32 | lo) >> 8; }

/* The exponents of groups q, 8 + q and 16 + q of a W1 row, a byte each: what quad q of the line kernel
 * needs of the row's three code lines. */
__host__ __device__ inline uint32_t w1_three(uint32_t lo, uint32_t hi, uint32_t q) {
  const uint64_t d = w1_deltas(lo, hi) >> (2u * q);
  return (lo & 255u) * 0x010101u + (((uint32_t)d & 3u) | ((uint32_t)(d >> 16) & 3u) << 8 | ((uint32_t)(d >> 32) & 3u) << 16);
}

/* The 24 exponents of W1's far row `r`, whose word has the low half `lo`: in the row's place in the W1 scale
 * plane where the record has KEPT that one (format 22), or else in `over`. */
template <bool KEPT>
__host__ __device__ inline const uint8_t* w1_far(const uint8_t* plane, uint32_t r, uint32_t lo) {
  return KEPT ? plane - kBack + r * kG1 : plane + kOver + lo * kG1;
}

/* Quad q of the line kernel wants groups 8l + q of a W2 row, l = 0 … 15. Their deltas are in the bytes
 * 8i + q (i = 0 … 3) of the row; `own` has those four, byte i from delta word 2i + q / 4. */
__host__ __device__ inline uint32_t w2_own(uint32_t own, uint32_t word, uint32_t q, uint32_t i) { return own | ((word >> (8u * (q & 3u))) & 255u) << (8u * i); }
__host__ __device__ inline uint32_t w2_delta(uint32_t own, uint32_t l) { return (own >> (8u * (l & 3u) + 2u * (l >> 2))) & 3u; }

/* The deltas of groups 32part … 32part + 31 of a W2 row from its eight delta words, group 32part + i in
 * bits 2i, 2i + 1. */
__host__ __device__ inline uint64_t w2_deltas(const uint32_t d[8], uint32_t part) {
  uint64_t r = 0u;
  for (uint32_t i = 0; i < 8u; i++) r |= (uint64_t)squeeze((d[i] >> (2u * part)) & 0x03030303u) << (8u * i);
  return r;
}

}  // namespace s2

#endif

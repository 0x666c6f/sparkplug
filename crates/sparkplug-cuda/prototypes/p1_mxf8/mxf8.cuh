/* mxf8.cuh — operands of the block-scaled FP8 tensor core (sm_121a) from stock MXFP8_T16 tiles.
 *
 * PROTOTYPE, not part of the build: build.rs compiles kernels/*.cu only. See ../README.md.
 *
 *   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
 *
 *   D[16×8] = (A · scale_A)[16×32] · (B · scale_B)[32×8] + C
 *
 * A and B are E4M3, a byte an element, with one UE8M0 scale per row of A and per column of B: over
 * the 32 values of K of one instruction. That is the encoding of MXFP8_T16 (WEIGHT_FORMAT.md §6.4):
 * a group of 32 columns of a tile is one instruction's A operand, codes and scales as stored.
 *
 * The tile order is that of `m16n8k16`, two bytes of a row per lane and k-step. `m16n8k32` wants four.
 * A lane's 8 stored bytes of a k-step hold exactly the two rows and four columns of two of its
 * registers, so two byte permutations make them — but the columns are not in the order the
 * instruction numbers K. Nothing depends on that order as long as B has the same one: `k_col` is
 * the column a K index of the instruction stands for, and activations are written in it.
 *
 * An INT4G32_T16 tile has the same order, a nibble an element (§6.3), and a code less its zero point is
 * an integer of −15 … 15, which E4M3 holds exactly: the stored codes are an A operand too, through a
 * table of 16 bytes a row that stays in registers, with no copy of the matrix and no rounding of a
 * weight. Its group scale is a BF16 and no power of two, so the instruction cannot apply it: the
 * kernel does, as K04 does.
 *
 * Everything but the instruction wrappers compiles for host and device. */
#ifndef SPARKPLUG_P1_MXF8_CUH
#define SPARKPLUG_P1_MXF8_CUH

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define P8_HD __host__ __device__ __forceinline__
#else
#define P8_HD inline
#endif

/* As P1_HAS_MXF4 (../p1_mxf4/mxf4.cuh): -arch=sm_121a also makes PTX for plain compute_121, which has
 * neither the block-scaled MMA nor (in this toolkit) its conversions. */
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define P8_HAS_MXF8 1
#else
#define P8_HAS_MXF8 0
#endif

namespace p8 {

/* ---- fragments of one MMA ---------------------------------------------------------------------
 *
 * Lane l is thread t = l % 4 of quad g = l / 4. Byte j of a register is bits 8j … 8j + 7.
 *   A  register r: row g + 8 (r % 2), K index 16 (r / 2) + 4 t + j
 *   B  register r: column g,          K index 16 r + 4 t + j
 *   C  register r: row g + 8 (r / 2), column 2 t + r % 2
 * `proto_bench check` reads all three back through the instruction on the device. */
constexpr uint32_t kRows = 16, kCols = 8, kK = 32;

/* The column, within a group of 32, that K index i of the instruction stands for. */
P8_HD constexpr uint32_t k_col(uint32_t i) { return (i & 16u) + 2u * ((i >> 2) & 3u) + (i & 1u) + 8u * ((i >> 1) & 1u); }

/* Byte e of lane l's 8 stored bytes of k-step s (WEIGHT_FORMAT.md §6.2): its row, and its column in the group. */
P8_HD constexpr uint32_t tile_row(uint32_t lane, uint32_t e) { return lane / 4u + 8u * ((e / 2u) % 2u); }
P8_HD constexpr uint32_t tile_col(uint32_t lane, uint32_t s, uint32_t e) { return 16u * s + 2u * (lane % 4u) + e % 2u + 8u * (e / 4u); }

/* Register r of A takes bytes kPick[r % 2][j] of the lane's stored word of k-step r / 2. */
constexpr uint32_t kPick[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};

constexpr bool tiles_are_fragments() {
  bool seen[32] = {};
  for (uint32_t i = 0; i < 32u; i++) {
    if (k_col(i) >= 32u || seen[k_col(i)]) return false;
    seen[k_col(i)] = true;
  }
  for (uint32_t l = 0; l < 32u; l++)
    for (uint32_t r = 0; r < 4u; r++)
      for (uint32_t j = 0; j < 4u; j++) {
        const uint32_t e = kPick[r % 2u][j], i = 16u * (r / 2u) + 4u * (l % 4u) + j;
        if (tile_row(l, e) != l / 4u + 8u * (r % 2u) || tile_col(l, r / 2u, e) != k_col(i)) return false;
      }
  return true;
}
static_assert(tiles_are_fragments(), "two byte permutations of a stored word are two registers of A, in the K order of k_col");

/* ---- scales ------------------------------------------------------------------------------------
 *
 * A lane passes a word for each operand, and {byte-id, thread-id} say whose byte counts: for A the
 * thread pair (2 id, 2 id + 1) of every quad, the even one for row g and the odd one for row g + 8;
 * for B thread id of every quad, for column g. The kernels here always pass {0, 0}: one piece of
 * code for every group, and the byte comes with the operand it belongs to. */
constexpr uint32_t kUnit = 127u; /* 2^0 */

/* ---- E4M3 ----------------------------------------------------------------------------------------
 *
 * Sign, four bits of exponent (bias 7), three of mantissa; exponent 0 is subnormal, 0x7F and 0xFF are
 * NaN, there is no infinity. The largest magnitude is 448. */
P8_HD float e4m3_decode(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  float v;
  if (e == 15u && m == 7u) {
    v = NAN;
  } else if (e == 0u) {
    v = (float)m * 0.001953125f;
  } else {
    v = (float)(8u + m) * (float)(1u << e) * 0.0009765625f; /* (1 + m/8) · 2^(e − 7) */
  }
  return (c & 0x80u) ? -v : v;
}

/* To the nearest code, ties to the even mantissa, magnitudes above 448 to 448: what
 * `cvt.rn.satfinite.e4m3x2.f32` does for a finite value (`proto_bench check` compares the two). */
P8_HD uint32_t e4m3_encode(float x) {
  uint32_t bits;
#if defined(__CUDA_ARCH__)
  bits = __float_as_uint(x);
#else
  memcpy(&bits, &x, 4);
#endif
  const uint32_t sign = (bits >> 24) & 0x80u;
  const float a = fabsf(x);
  if (!(a < 448.0f)) return sign | 0x7Eu;
  if (a < 0.015625f) return sign | (uint32_t)rintf(a * 512.0f); /* subnormal: steps of 2^-9; 8 is the first normal */
  const uint32_t e = ((bits >> 23) & 255u) - 120u;             /* 1 … 15 */
  const uint32_t q = (uint32_t)rintf(a * (float)(1u << (15u - e)) * 0.03125f); /* a · 2^(3 − (e − 7)): 8 … 16 */
  return sign | ((e << 3) + q - 8u);                                           /* 16 carries into the exponent */
}

/* ---- INT4G32_T16 codes as an A operand ----------------------------------------------------------
 *
 * The code of the integer d, −15 … 15: 2^e ≤ |d| < 2^(e + 1) has exponent e + 7 and the three bits
 * of |d| below its leading one. No rounding: |d| has four bits. Zero is code 0. */
P8_HD constexpr uint32_t e4m3_of_int(int d) {
  const uint32_t a = d < 0 ? (uint32_t)-d : (uint32_t)d, e = a >= 8u ? 3u : a >= 4u ? 2u : a >= 2u ? 1u : 0u;
  return a == 0u ? 0u : (d < 0 ? 0x80u : 0u) | ((e + 7u) << 3) | ((a << (3u - e)) & 7u);
}
/* What a code of a normal E4M3 integer stands for, 99 for any other code: (1 + m/8) · 2^(e − 7), times 8, is (8 + m) << (e − 7). */
constexpr int int_of_e4m3(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if (c == 0u) return 0;
  if (e < 7u || e > 10u || ((8u + m) << (e - 7u)) % 8u != 0u) return 99;
  const int v = (int)(((8u + m) << (e - 7u)) / 8u);
  return (c & 0x80u) ? -v : v;
}
constexpr bool ints_are_exact() {
  for (int d = -15; d <= 15; d++)
    if (int_of_e4m3(e4m3_of_int(d)) != d) return false;
  return true;
}
static_assert(ints_are_exact(), "E4M3 holds every code less a zero point");

/* A row's zero point makes a table of 16 bytes: entry c is the operand of code c, (c − zp). A lane
 * holds the table of each of its two rows in four registers, and __byte_perm looks four codes up at
 * once: it takes the low three bits of each selector nibble, so one permutation reads entries 0 … 7,
 * a second 8 … 15, and a third, of the selector shifted by one over zeros and ones, says which of the
 * two each byte takes. No load, and no code leaves its register. Word 4 zp + i of the tables holds
 * entries 4 i … 4 i + 3 of zero point zp. */
constexpr uint32_t kInt4Tables = 16u * 4u; /* words */
P8_HD constexpr uint32_t int4_table(uint32_t word) {
  const int zp = (int)(word >> 2), c = (int)(4u * (word & 3u));
  return e4m3_of_int(c - zp) | (e4m3_of_int(c + 1 - zp) << 8) | (e4m3_of_int(c + 2 - zp) << 16) | (e4m3_of_int(c + 3 - zp) << 24);
}
constexpr bool tables_are_codes() {
  for (uint32_t zp = 0; zp < 16u; zp++)
    for (uint32_t c = 0; c < 16u; c++)
      if (int_of_e4m3((int4_table(4u * zp + c / 4u) >> (8u * (c % 4u))) & 255u) != (int)c - (int)zp) return false;
  return true;
}
static_assert(tables_are_codes(), "a row's table is (code − zero point) for all 16 codes and 16 zero points");

/* The row's four codes of a stored word as selector nibbles: `pick` is 0x20 for the lane's row
 * (bytes 0 and 2 of the word: nibbles 0, 1, 4, 5) and 0x31 for the row 8 below (kPick). Then the
 * register of A: t is the row's table. */
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t int4_operand(uint32_t word, uint32_t pick, const uint4& t) {
  const uint32_t sel = __byte_perm(word, word, pick);
  const uint32_t lo = __byte_perm(t.x, t.y, sel), hi = __byte_perm(t.z, t.w, sel), top = __byte_perm(0u, 0xFFFFFFFFu, sel >> 1);
  return (lo & ~top) | (hi & top);
}
#endif
/* The same on the host, by the definition of __byte_perm: selector nibble i, its low three bits, names the byte. */
P8_HD constexpr uint32_t byte_perm_host(uint32_t x, uint32_t y, uint32_t s) {
  const uint64_t v = (uint64_t)x | ((uint64_t)y << 32);
  uint32_t r = 0;
  for (uint32_t i = 0; i < 4u; i++) r |= (uint32_t)((v >> (8u * ((s >> (4u * i)) & 7u))) & 255u) << (8u * i);
  return r;
}
constexpr bool operands_are_codes() {
  for (uint32_t zp = 0; zp < 16u; zp++)
    for (uint32_t word : {0x76543210u, 0xFEDCBA98u, 0x08F7A1E6u, 0x5B3C9D24u}) /* every code in every place of a row */
      for (uint32_t row = 0; row < 2u; row++) {
        const uint32_t sel = byte_perm_host(word, word, row ? 0x31u : 0x20u);
        const uint32_t lo = byte_perm_host(int4_table(4u * zp), int4_table(4u * zp + 1u), sel), hi = byte_perm_host(int4_table(4u * zp + 2u), int4_table(4u * zp + 3u), sel);
        const uint32_t top = byte_perm_host(0u, 0xFFFFFFFFu, sel >> 1), a = (lo & ~top) | (hi & top);
        for (uint32_t j = 0; j < 4u; j++)
          if (int_of_e4m3((a >> (8u * j)) & 255u) != (int)((word >> (4u * kPick[row][j])) & 15u) - (int)zp) return false;
      }
  return true;
}
static_assert(operands_are_codes(), "three permutations and a select make a register of A from a stored word");

/* ---- activations as a B operand ------------------------------------------------------------------
 *
 * A row of activations takes one scale, the least 2^(s − 127) that brings its largest magnitude to
 * 448 or less, and each value the nearest E4M3 code. A value is then off by at most 1/16 of itself,
 * and by 1/17 to 1/34 on average over a binade: this is a lossy operand, unlike the digits of
 * ../p1_mxf4. E4M3 has 14 binades of normal values below the largest, so one scale a row loses
 * nothing that a scale per 32 columns would keep: what falls below them is off by 2^-18 of the row's
 * largest value at most.
 *
 * One scale for all of a row's K leaves the sums: the instruction runs with unit scales for B, and
 * the kernel multiplies the row's outputs by 2^(s − 127) at the end, which is exact. So an operand
 * is its codes and nothing else: a byte a value.
 *
 * `a` is the magnitude of the row's largest BF16, its bits without the sign. A row with a NaN or an
 * infinity has scale 255, and every output of it is NaN: the fault is not lost. */
P8_HD constexpr uint32_t act_scale(uint32_t a) {
  const uint32_t e = (a + 0x1Fu) >> 7; /* the exponent, one more when the mantissa is above 1.75 */
  return (a >> 7) == 255u ? 255u : e < 9u ? 1u : e - 8u;
}
/* 2^(127 − s) as FP32 bits: a value times this is the number E4M3 has to hold. */
P8_HD constexpr uint32_t act_unscale_bits(uint32_t s) { return s == 255u ? 0u : (254u - s) << 23; }
/* 2^(s − 127) as FP32 bits, NaN for 255: what a row's sums are multiplied by. s is 1 … 255. */
P8_HD constexpr uint32_t act_rescale_bits(uint32_t s) { return s == 255u ? 0x7FC00000u : s << 23; }

/* A row of K activations is K bytes of codes and a tail of 16 bytes whose first is the row's scale.
 * The codes of a group of 32 columns are four records of 8 bytes, one a thread of a quad: the two
 * registers of B, K indices 4t … 4t + 3 and 16 + 4t … 19 + 4t in the order of k_col. A lane's
 * operand of an MMA is one 8-byte load, and a row is half the bytes of its BF16. */
constexpr uint32_t kRecord = 8u, kRowTail = 16u;
P8_HD constexpr uint64_t act_stride(uint32_t k) { return (uint64_t)k + kRowTail; }
P8_HD constexpr uint64_t act_bytes(uint64_t rows, uint32_t k) { return rows * act_stride(k); }

/* ---- the instructions --------------------------------------------------------------------------- */

#if defined(__CUDACC__)

/* C += A · B, the scales from byte 0 of threads 0 and 1 (A) and of thread 0 (B) of every quad. */
__device__ __forceinline__ void mma_mxf8(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if P8_HAS_MXF8
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
  __trap(); /* the compute_121 pass of -arch=sm_121a: never the code that runs on sm_121a */
#endif
}

/* C = A · B, the scales as above: a sum that something else than the instruction has to scale. */
__device__ __forceinline__ void mma_mxf8_new(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if P8_HAS_MXF8
  const float zero = 0.0f;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10}, %11, {0,0}, %12, {0,0};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(zero), "r"(sa), "r"(sb));
#else
  __trap();
#endif
}

/* The same with selectors given: `proto_bench check` finds out what they select. */
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
__device__ __forceinline__ void mma_mxf8_sel(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
#if P8_HAS_MXF8
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "n"(BYTE_A), "n"(THREAD_A), "r"(sb), "n"(BYTE_B), "n"(THREAD_B));
#else
  __trap();
#endif
}

/* Two finite FP32 values as E4M3 codes, `lo` in the low byte. */
__device__ __forceinline__ uint32_t pack_e4m3(float lo, float hi) {
#if P8_HAS_MXF8
  uint32_t r;
  asm("{\n .reg .b16 t;\n cvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\n cvt.u32.u16 %0, t;\n}" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  return e4m3_encode(lo) | (e4m3_encode(hi) << 8);
#endif
}

#endif

}  // namespace p8

#endif

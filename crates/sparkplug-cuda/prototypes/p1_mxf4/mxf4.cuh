/* mxf4.cuh — operands of the block-scaled FP4 tensor core (sm_121a) from the checkpoint's MXFP4 records.
 *
 * PROTOTYPE, not part of the build: build.rs compiles kernels/*.cu only. See ../README.md.
 *
 *   mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0
 *
 *   D[16×8] = (A · scale_A)[16×64] · (B · scale_B)[64×8] + C
 *
 * A and B are E2M1, four bits an element, with one UE8M0 scale per 32 elements of K: the encoding of
 * the checkpoint's MXFP4 experts (WEIGHT_FORMAT.md §6.6). A record of them therefore is the A operand:
 * no code is decoded, converted or requantised. B has to be E2M1 too, and activations are FP16, so
 * an activation is split into D digits, each an E2M1 operand of its own (`Digits` below). The digits
 * accumulate into one C, which makes the product exact up to the split's grid.
 *
 * Everything but the instruction wrappers compiles for host and device: ../hosttest checks the maps
 * against the PTX ISA, CUTLASS's sm120 layouts and sparkplug-core's reference decode. */
#ifndef SPARKPLUG_P1_MXF4_CUH
#define SPARKPLUG_P1_MXF4_CUH

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <type_traits>

#if defined(__CUDACC__)
#define P1_HD __host__ __device__ __forceinline__
#else
#define P1_HD inline
#endif

/* nvcc -arch=sm_121a (build.rs) also makes PTX for plain compute_121, which has no block-scaled MMA:
 * there the wrapper must not emit it. Only the arch-specific pass becomes sm_121a machine code. */
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define P1_HAS_MXF4 1
#else
#define P1_HAS_MXF4 0
#endif

namespace p1 {

/* ---- fragments of one MMA ---------------------------------------------------------------------
 *
 * Lane l is thread t = l % 4 of quad g = l / 4. Nibble i of a register is bits 4i … 4i + 3. */

constexpr uint32_t kRows = 16, kCols = 8, kK = 64; /* m16n8k64 */
constexpr uint32_t kBlock = 32;                    /* elements of K under one scale (scale_vec::2X) */

struct At {
  uint32_t r, c;
};

/* Element of A (row, k) in nibble i of register `reg` (0 … 3). */
P1_HD constexpr At a_at(uint32_t lane, uint32_t reg, uint32_t i) { return {lane / 4u + 8u * (reg & 1u), 32u * (reg >> 1) + 8u * (lane & 3u) + i}; }
/* Element of B (k, column) in nibble i of register `reg` (0, 1). */
P1_HD constexpr At b_at(uint32_t lane, uint32_t reg, uint32_t i) { return {32u * reg + 8u * (lane & 3u) + i, lane / 4u}; }
/* Element of C and D (row, column) in register `reg` (0 … 3). */
P1_HD constexpr At c_at(uint32_t lane, uint32_t reg) { return {lane / 4u + 8u * (reg >> 1), 2u * (lane & 3u) + (reg & 1u)}; }

/* A row of a record's code plane is 8 words per 64 columns, the even column in the low nibble: word w
 * holds columns 8w … 8w + 7, column 8w + i in nibble i. Register `reg` of A is one such word as it is
 * stored, and register `reg` of B the same word of a digit plane (`Digits::word`). */
P1_HD constexpr At a_word(uint32_t lane, uint32_t reg) { return {lane / 4u + 8u * (reg & 1u), 4u * (reg >> 1) + (lane & 3u)}; }
P1_HD constexpr At b_word(uint32_t lane, uint32_t reg) { return {4u * reg + (lane & 3u), lane / 4u}; }

constexpr bool words_are_fragments() {
  for (uint32_t l = 0; l < 32u; l++) {
    for (uint32_t i = 0; i < 8u; i++) {
      for (uint32_t r = 0; r < 4u; r++) {
        if (a_at(l, r, i).r != a_word(l, r).r || a_at(l, r, i).c != 8u * a_word(l, r).c + i) return false;
      }
      for (uint32_t r = 0; r < 2u; r++) {
        if (b_at(l, r, i).c != b_word(l, r).c || b_at(l, r, i).r != 8u * b_word(l, r).r + i) return false;
      }
    }
  }
  return true;
}
static_assert(words_are_fragments(), "a stored u32 is a fragment register, unchanged");

/* ---- scales ------------------------------------------------------------------------------------
 *
 * One MMA takes two scales per row of A and two per column of B: K elements 0 … 31 and 32 … 63. A
 * lane passes a 32-bit word of scale bytes, and {byte-id, thread-id} choose which bytes of whose
 * word count:
 *
 *   A   thread-id 0 or 1: the pair of threads (0, 1) or (2, 3) of every quad. The even thread gives
 *       the scales of row g, the odd one those of row g + 8.
 *   B   thread-id 0 … 3: that thread of every quad gives the scales of column g.
 *   byte-id 0 or 2: the word's lower or upper two bytes, the lower byte for K 0 … 31.
 *
 * So the scale bytes of a row, in the order they are stored, serve 128 columns per word, and the
 * words of a quad serve 256 (A, one word a lane) or 512 (B): a K tile of 384 or 512 columns needs two
 * words of A and one of B per lane, loaded once. MMA `s` of a tile takes its scales with these. */
P1_HD constexpr uint32_t a_byte(uint32_t s) { return (s & 1u) * 2u; }
P1_HD constexpr uint32_t a_thread(uint32_t s) { return (s >> 1) & 1u; }
P1_HD constexpr uint32_t a_reg(uint32_t s) { return s >> 2; } /* which of the lane's words */
P1_HD constexpr uint32_t b_byte(uint32_t s) { return (s & 1u) * 2u; }
P1_HD constexpr uint32_t b_thread(uint32_t s) { return (s >> 1) & 3u; }

/* The words a lane loads: word `c` of the scale bytes of A row or B column `r` within its MMA tile. */
P1_HD constexpr At sa_word(uint32_t lane, uint32_t q) { return {lane / 4u + 8u * (lane & 1u), 2u * q + ((lane & 3u) >> 1)}; }
P1_HD constexpr At sb_word(uint32_t lane, uint32_t words) { return {lane / 4u, (lane & 3u) % words}; }

/* ---- activations as E2M1 digits ----------------------------------------------------------------
 *
 * The codes 0 … 4 of E2M1 are 0, 0.5, 1, 1.5, 2: the integers 0 … 4 in units of one half, and bit 3 is
 * the sign. So a signed digit q in −4 … 4 has the code |q| | (q < 0) << 3, and a number in balanced
 * radix 8 is a sum of E2M1 operands whose scales are 2^3 apart.
 *
 * A block of 32 activations takes the exponent field of its largest magnitude, 2^k <= max < 2^(k+1),
 * as the UE8M0 byte e of digit 0; digit d has e − 3d. The digits hold n = rint(x / u) on the grid
 * u = 2^(k + 2 − 3D):
 *
 *   |x − Σ_d digit_d| <= u / 2 = 2^(k + 1 − 3D)
 *
 *   D = 4   u = 2^(k − 10), an FP16 ulp of the block's maximum: every FP16 in that binade is exact, a
 *           smaller one is off by at most the half ulp to which FP16 rounds the maximum itself.
 *   D = 3   u = 2^(k − 7), a BF16 ulp of the maximum.
 *   D = 1   plain FP4 activations, 2^(k − 1): lossy, for measuring what the instruction could give.
 *
 * A block with a NaN or an infinity has the field 255, UE8M0's NaN: the product is NaN, and the fault
 * is not lost. */
template <uint32_t D>
struct Digits {
  static_assert(D >= 1u && D <= 7u, "the grid integer is at most 4 · 8^(D − 1) and must be exact in FP32");
  static constexpr uint32_t kLowest = 3u * (D - 1u) + 1u; /* least e whose last digit has a UE8M0 scale */

  static constexpr int32_t kBias = 4 * ((1 << (3u * (D - 1u))) - 1) / 7; /* 4 in every digit but the first */

  /* The scale byte of digit 0 from the FP32 bits of the block's largest magnitude. */
  static P1_HD uint32_t scale(uint32_t max_bits) {
    const uint32_t e = (max_bits & 0x7FFFFFFFu) >> 23;
    return e < kLowest ? kLowest : e;
  }

  /* x on the block's grid. The factor 2^(128 − e + 3(D − 1)) is a power of two: the product is exact. */
  static P1_HD int32_t grid(float x, uint32_t e) {
    if (e == 255u) return 0;
    const uint32_t bits = (255u - e + 3u * (D - 1u)) << 23;
    float f;
#if defined(__CUDA_ARCH__)
    f = __uint_as_float(bits);
    return __float2int_rn(x * f);
#else
    memcpy(&f, &bits, 4);
    return (int32_t)rintf(x * f);
#endif
  }

  /* The codes of a grid integer: nibble d is digit d, digit 0 the most significant. */
  static P1_HD uint32_t codes(int32_t n) {
    const int32_t t = n + kBias;
    const int32_t top = t >> (3u * (D - 1u)); /* −4 … 4 */
    uint32_t out = top < 0 ? (uint32_t)(8 - top) : (uint32_t)top;
    for (uint32_t d = 1; d < D; d++) {
      const uint32_t o = ((uint32_t)t >> (3u * (D - 1u - d))) & 7u; /* the digit plus 4 */
      out |= ((0x32109ABCu >> (4u * o)) & 15u) << (4u * d);         /* the codes of −4 … 3 */
    }
    return out;
  }

  /* Digit d's share of the word that holds this column: OR over the eight columns of an octet. */
  static P1_HD constexpr uint32_t word(uint32_t codes, uint32_t d, uint32_t col) { return ((codes >> (4u * d)) & 15u) << (4u * (col & 7u)); }

  /* Four scale bytes of digit 0 as those of digit d: no byte borrows, each is >= kLowest > 3d. */
  static P1_HD constexpr uint32_t scales(uint32_t word0, uint32_t d) { return word0 - 0x03030303u * d; }
};

/* Bytes of a row of K activations as digits: 32 columns of a digit are 16 bytes, a block's digits are
 * adjacent, so 64 columns at D = 4 are one line of 128 bytes. Its scale bytes are a plane of their own. */
template <uint32_t D>
P1_HD constexpr uint32_t digit_row_bytes(uint32_t k) {
  return k / 2u * D;
}
template <uint32_t D>
P1_HD constexpr uint32_t digit_at(uint32_t block, uint32_t d) {
  return (block * D + d) * 16u;
}

/* ---- a K tile in shared memory -----------------------------------------------------------------
 *
 * M rows of A and N columns of B over TK columns of K, with D digits. Both operands are stored in
 * pieces of 16 bytes (32 elements of K of one row or column), which is what cp.async moves, and the
 * pieces of eight consecutive rows are 128 consecutive bytes: a matrix of ldmatrix.m8n8 then touches
 * every bank once. ldmatrix.x4 delivers the A fragment of an MMA, or the B fragments of 16 columns. */
template <uint32_t M_, uint32_t N_, uint32_t TK_, uint32_t D_>
struct Tile {
  static constexpr uint32_t M = M_, N = N_, TK = TK_, D = D_;
  static_assert(M % 16u == 0 && N % 16u == 0 && (TK == 256u || TK == 384u || TK == 512u) && D >= 1u && D <= 4u, "tiles of the MXF4 kernels");
  static constexpr uint32_t H = TK / kBlock; /* blocks of 32 columns: scale bytes per row */
  static constexpr uint32_t kA = 0, kSa = kA + H * M * 16u, kB = kSa + M * H, kSb = kB + H * D * N * 16u, kBytes = kSb + N * H;

  static P1_HD constexpr uint32_t a(uint32_t h, uint32_t row) { return kA + (h * (M / 8u) + row / 8u) * 128u + (row % 8u) * 16u; }
  static P1_HD constexpr uint32_t b(uint32_t h, uint32_t d, uint32_t col) { return kB + ((h * D + d) * (N / 8u) + col / 8u) * 128u + (col % 8u) * 16u; }
  static P1_HD constexpr uint32_t sa(uint32_t row, uint32_t word) { return kSa + row * H + word * 4u; }
  static P1_HD constexpr uint32_t sb(uint32_t col, uint32_t word) { return kSb + col * H + word * 4u; }

  /* What lane l passes ldmatrix.m8n8.x4: matrix x = l / 8 lands in register x. For A, row tile wm and
   * MMA s: a_word's order. For B, digit d of the 16 columns wn: registers 0, 1 are the fragment of
   * columns 0 … 7 and 2, 3 that of columns 8 … 15. */
  static P1_HD constexpr uint32_t a_addr(uint32_t lane, uint32_t wm, uint32_t s) { return a(2u * s + (lane >> 4), 16u * wm + 8u * ((lane >> 3) & 1u) + (lane & 7u)); }
  static P1_HD constexpr uint32_t b_addr(uint32_t lane, uint32_t wn, uint32_t s, uint32_t d) {
    return b(2u * s + ((lane >> 3) & 1u), d, 16u * wn + 8u * (lane >> 4) + (lane & 7u));
  }
};

/* ---- the instructions --------------------------------------------------------------------------- */

#if defined(__CUDACC__)

/* C += A · B with the selectors of MMA S of a tile. */
template <uint32_t S>
__device__ __forceinline__ void mma_mxf4(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
#if P1_HAS_MXF4
  asm volatile(
      "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "n"(a_byte(S)), "n"(a_thread(S)), "r"(sb), "n"(b_byte(S)), "n"(b_thread(S)));
#else
  __trap(); /* the compute_121 pass of -arch=sm_121a: never the code that runs on sm_121a */
#endif
}

/* Four matrices of eight 16-byte rows, whose addresses lanes 8r … 8r + 7 give for register r. */
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}

#elif defined(SPARKPLUG_CUDA_EMU_H) /* the CPU tests: ../hosttest/emu */
}  // namespace p1
#include "mxf4_emu.h"
namespace p1 {
#endif

/* f(S), … f(E − 1), each with its number as a constant: the selectors of an MMA are immediates. */
template <uint32_t S, uint32_t E, class F>
__device__ __forceinline__ void each(F&& f) {
  if constexpr (S < E) {
    f(std::integral_constant<uint32_t, S>{});
    each<S + 1u, E>(f);
  }
}

}  // namespace p1

#endif

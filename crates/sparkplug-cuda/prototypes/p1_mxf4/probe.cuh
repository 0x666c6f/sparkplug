/* probe.cuh — operands read back through the tensor core: a stored matrix times the unit matrix.
 *
 * PROTOTYPE, not part of the build. See ../README.md. The CPU tests run these kernels on the emulated
 * instruction and compare with sparkplug-core's decode; ../bench/bench.cu (`check`) runs the same
 * kernels on the device. If both agree, the emulator's reading of the ISA is the hardware's. */
#ifndef SPARKPLUG_P1_PROBE_CUH
#define SPARKPLUG_P1_PROBE_CUH

#include "mxf4.cuh"

namespace p1 {

constexpr uint32_t kOne = 2u, kUnit = 0x7F7F7F7Fu; /* the E2M1 code of 1, and four scales 2^0 */

/* Every element of a record's matrix [rows, k] into out[rows][k]. A is what the kernel hands the
 * instruction: the record's words as fragments, its scale words, and the selectors of a 512-column
 * tile. An MMA sums two blocks of 32 columns, so a NaN scale makes NaN of 64. One warp a block, rows / 16
 * blocks. */
__global__ void k_decode_a(const uint8_t* codes, const uint8_t* scales, uint32_t rows, uint32_t k, float* out) {
  const uint32_t lane = threadIdx.x, m0 = blockIdx.x * 16u;
  if (m0 >= rows) return;
  for (uint32_t k0 = 0; k0 < k; k0 += 512u) {
    uint32_t sa[2] = {0, 0};
    for (uint32_t q = 0; q < 2u; q++) {
      const At at = sa_word(lane, q);
      if (k0 + 256u * q < k) sa[q] = *(const uint32_t*)(scales + (m0 + at.r) * (k / 32u) + k0 / 32u + 4u * at.c);
    }
    each<0u, 8u>([&](auto step) {
      constexpr uint32_t S = decltype(step)::value;
      const uint32_t ks = k0 + 64u * S;
      if (ks < k) {
        uint32_t a[4];
        for (uint32_t r = 0; r < 4u; r++) {
          const At at = a_word(lane, r);
          a[r] = *(const uint32_t*)(codes + (m0 + at.r) * (k / 2u) + ks / 2u + 4u * at.c);
        }
        for (uint32_t j = 0; j < 64u; j += 8u) {
          uint32_t b[2] = {0, 0};
          for (uint32_t r = 0; r < 2u; r++) {
            for (uint32_t i = 0; i < 8u; i++) {
              const At at = b_at(lane, r, i);
              if (at.r == j + at.c) b[r] |= kOne << (4u * i);
            }
          }
          float c[4] = {0, 0, 0, 0};
          mma_mxf4<S>(c, a, b, sa[a_reg(S)], kUnit);
          for (uint32_t r = 0; r < 4u; r++) out[(m0 + c_at(lane, r).r) * k + ks + j + c_at(lane, r).c] = c[r];
        }
      }
    });
  }
}

/* The same for activations [rows, k] stored as D digits (k_p1_digits): the unit matrix times B, summed over the
 * digits. One warp a block, rows / 8 blocks. */
template <uint32_t D>
__global__ void k_decode_b(const uint8_t* q, const uint8_t* e, uint32_t rows, uint32_t k, float* out) {
  const uint32_t lane = threadIdx.x, n0 = blockIdx.x * 8u;
  if (n0 >= rows) return;
  for (uint32_t k0 = 0; k0 < k; k0 += 256u) {
    const At sat = sb_word(lane, 2u);
    const uint32_t sb = *(const uint32_t*)(e + (n0 + sat.r) * (k / 32u) + k0 / 32u + 4u * sat.c);
    each<0u, 4u>([&](auto step) {
      constexpr uint32_t S = decltype(step)::value;
      const uint32_t ks = k0 + 64u * S;
      for (uint32_t j = 0; j < 64u; j += 16u) {
        uint32_t a[4] = {0, 0, 0, 0};
        for (uint32_t r = 0; r < 4u; r++) {
          for (uint32_t i = 0; i < 8u; i++) {
            const At at = a_at(lane, r, i);
            if (at.c == j + at.r) a[r] |= kOne << (4u * i);
          }
        }
        float c[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < D; d++) {
          uint32_t b[2];
          for (uint32_t r = 0; r < 2u; r++) {
            const At at = b_word(lane, r);
            b[r] = *(const uint32_t*)(q + (n0 + at.c) * digit_row_bytes<D>(k) + digit_at<D>(ks / 32u + at.r / 4u, d) + 4u * (at.r % 4u));
          }
          mma_mxf4<S>(c, a, b, kUnit, Digits<D>::scales(sb, d));
        }
        for (uint32_t r = 0; r < 4u; r++) out[(n0 + c_at(lane, r).c) * k + ks + j + c_at(lane, r).r] = c[r];
      }
    });
  }
}

}  // namespace p1

#endif

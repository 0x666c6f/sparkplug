/* mxf4_emu.h — the device instructions of ../../p1_mxf4/mxf4.cuh on the CPU. Included by it.
 *
 * What an operand register holds is written here from CUTLASS's sm120 traits, not from the maps of
 * mxf4.cuh, which come from the text of the PTX ISA: a mistake in either shows as a difference. */
#ifndef SPARKPLUG_MXF4_EMU_H
#define SPARKPLUG_MXF4_EMU_H

namespace p1 {

/* How D = C + Σ is rounded, which the ISA leaves open beyond "at least single precision": 0, one rounding
 * of the exact sum; 1, an FP32 addition for each of the 64 products, the worst it allows. */
extern thread_local int emu_rounding; /* a test sets it for itself */

/* An E2M1 code in halves. */
inline int e2m1_halves(uint32_t c) {
  static const int8_t mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

/* mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 with the
 * selectors {BYTE_A, THREAD_A}, {BYTE_B, THREAD_B}. Operands of a lane: c[4], a[4], b[2], scale a, scale b.
 *
 * Element v of register r of thread t, CUTLASS include/cute/atom/mma_traits_sm120.hpp (BSD-3), 16×8×64:
 *   A  Shape ((4, 8), (8, 2, 2))  Stride ((128, 1), (16, 8, 512))  index = m + 16 k
 *   B  Shape ((4, 8), (8, 2))     Stride ((64, 1), (8, 256))       index = n + 8 k
 *   scale A  Shape (2, 2, 8)      Stride (8, 0, 1)                 index = m
 *   scale B  Shape (4, 8)         Stride (0, 1)                    index = n */
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mxf4_warp(emu::Lane* const l[32]) {
  static_assert((BYTE_A == 0 || BYTE_A == 2) && THREAD_A < 2 && (BYTE_B == 0 || BYTE_B == 2) && THREAD_B < 4, "selectors of scale_vec::2X");
  int8_t a[16][64], b[8][64];
  uint32_t ea[16][2], eb[8][2];
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t t0 = t % 4, t1 = t / 4, *in = l[t]->in;
    for (uint32_t v = 0; v < 32; v++) {
      const uint32_t i = t0 * 128 + t1 + (v % 8) * 16 + (v / 8 % 2) * 8 + (v / 16) * 512;
      a[i % 16][i / 16] = (int8_t)e2m1_halves(in[4 + v / 8] >> (4 * (v % 8)) & 15u);
    }
    for (uint32_t v = 0; v < 16; v++) {
      const uint32_t i = t0 * 64 + t1 + (v % 8) * 8 + (v / 8) * 256;
      b[i % 8][i / 8] = (int8_t)e2m1_halves(in[8 + v / 8] >> (4 * (v % 8)) & 15u);
    }
    for (uint32_t h = 0; h < 2; h++) {
      if (t0 / 2 == THREAD_A) ea[(t % 2) * 8 + t1][h] = in[10] >> (8 * (BYTE_A + h)) & 255u;
      if (t0 == THREAD_B) eb[t1][h] = in[11] >> (8 * (BYTE_B + h)) & 255u;
    }
  }
  float d[16][8];
  for (uint32_t t = 0; t < 32; t++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&d[t / 4 + 8 * (r / 2)][2 * (t % 4) + r % 2], &l[t]->in[r], 4);
  for (uint32_t m = 0; m < 16; m++) {
    for (uint32_t n = 0; n < 8; n++) {
      double sum = 0;
      bool nan = false;
      for (uint32_t h = 0; h < 2; h++) {
        nan |= ea[m][h] == 255u || eb[n][h] == 255u;
        const double unit = ldexp(0.25, (int)(ea[m][h] + eb[n][h]) - 254); /* two halves, two scales 2^(e − 127) */
        int32_t s = 0;
        for (uint32_t k = 0; k < 32; k++) s += (int32_t)a[m][32 * h + k] * b[n][32 * h + k];
        sum += s * unit;
        if (emu_rounding == 1)
          for (uint32_t k = 0; k < 32; k++) d[m][n] += (float)((int32_t)a[m][32 * h + k] * b[n][32 * h + k] * unit);
      }
      if (emu_rounding == 0) d[m][n] = (float)((double)d[m][n] + sum);
      if (nan) d[m][n] = emu::bits<float>(emu::kNan);
    }
  }
  for (uint32_t t = 0; t < 32; t++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&l[t]->out[r], &d[t / 4 + 8 * (r / 2)][2 * (t % 4) + r % 2], 4);
}

template <uint32_t S>
void mma_mxf4(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
  uint32_t in[12];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  in[10] = sa;
  in[11] = sb;
  memcpy(c, emu::warp_op(mxf4_warp<a_byte(S), a_thread(S), b_byte(S), b_thread(S)>, in, 12).out, 16);
}

inline void ldmatrix_x4(uint32_t r[4], const void* p) { emu::ldmatrix_x4(r, p); }
inline void cp_async8(void* dst, const void* src) { emu::copy_async(dst, src, 8u); }

}  // namespace p1

#endif

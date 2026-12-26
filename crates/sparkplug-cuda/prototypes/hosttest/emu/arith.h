/* arith.h — the device's FP32 and FP16 instructions on the CPU, bit for bit on every host.
 *
 * Nothing here needs a fused multiply-add of the machine or of its C library: a CPU without the instruction, and a
 * library whose fmaf rounds twice, give the same bits. tests/arith.rs holds each function to numbers worked out by
 * hand and to a second implementation.
 *
 * Subnormal operands and results are kept, as nvcc does without -ftz (../../../build.rs passes no such option).
 * build.rs turns the host compiler's contraction off. With it g++ may make one instruction of an __fmul_rn and the
 * __fadd_rn behind it, which nvcc never does, and a plain `a * b + c` would depend on what the machine has.
 *
 * Not the device's bits: a plain `a * b + c`, of which nvcc makes one fma and which has two roundings here; a NaN out of
 * a plain operator; and what is left to the C library (tanhf, expf). */
#ifndef SPARKPLUG_EMU_ARITH_H
#define SPARKPLUG_EMU_ARITH_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static_assert(FLT_EVAL_METHOD == 0, "float has to be computed in FP32 and double in FP64");

namespace emu {

template <class To, class From>
inline To bits(From v) {
  static_assert(sizeof(To) == sizeof(From), "a copy of bits");
  To r;
  memcpy(&r, &v, sizeof r);
  return r;
}

/* The one NaN that instructions make, whatever NaN they are given: positive, every bit of the mantissa set. The PTX ISA
 * leaves the bits open; these are the ones in NVIDIA's host versions of the conversions (cuda_fp16.hpp). A host's own
 * differ from machine to machine. */
constexpr uint32_t kNan = 0x7FFFFFFFu;
inline float result(float v) { return v != v ? bits<float>(kNan) : v; }

inline float mul_rn(float a, float b) { return result(a * b); }
inline float add_rn(float a, float b) { return result(a + b); }

/* __fdiv_rn in sampler_math.cuh needs one FP32 rounding. Multiplying by a rounded reciprocal already differs at 5/3.
 * Like add_rn and mul_rn, use the host's default nearest-even mode with gradual underflow. */
inline float div_rn(float a, float b) { return result(a / b); }

/* a · b + c, rounded once, to nearest, ties to even: fma.rn.f32.
 *
 * The product is exact in FP64: 48 bits, and exponents of FP32 cannot leave its range. The sum is not, and rounding
 * it to FP64 and then to FP32 goes wrong where the first rounding ends on a tie of the second. So the first one is made to
 * round to odd: the sum's last bit is set if anything was lost. FP64 has more than two bits over FP32, and then the
 * second rounding gives what one rounding of the exact sum does, subnormal results included. */
inline float fma_rn(float a, float b, float c) {
  const double p = (double)a * (double)b;
  double s = p + (double)c;
  if (s - s == 0.0) { /* finite */
    const double t = s - p, lost = (p - (s - t)) + ((double)c - t); /* p + c = s + lost, exactly */
    if (lost != 0.0 && (bits<uint64_t>(s) & 1u) == 0u) s = bits<double>(bits<uint64_t>(s) + ((lost > 0.0) == (s > 0.0) ? 1 : -1));
  }
  return result((float)s);
}

/* cvt.rni.s32.f32: ties to even; what does not fit is the nearest integer that does, and a NaN is 0. */
inline int32_t int_rn(float v) {
  if (v != v) return 0;
  if (v >= 0x1p31f) return INT32_MAX;
  if (v < -0x1p31f) return INT32_MIN;
  return (int32_t)rintf(v);
}

/* cvt.rn.f16.f32: from 65,520 on infinity. In steps of 2^(e − 137), the last place of an FP16 whose exponent field in
 * FP32 is e; all subnormal ones have the step of the least normal exponent, 113. 1,024 steps are one exponent, so that a
 * value that rounds up to the next power of two, or from a subnormal to a normal number, is right by itself. */
inline uint16_t half_rn(float v) {
  const uint32_t u = bits<uint32_t>(v), sign = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return 0x7FFFu;
  if (a >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);
  const uint32_t e = a >> 23 < 113u ? 113u : a >> 23;
  const uint32_t steps = (uint32_t)rintf(bits<float>(a) * bits<float>((264u - e) << 23)); /* times a power of two: exact */
  return (uint16_t)(sign | (((e - 113u) << 10) + steps));
}

/* cvt.f32.f16: exact. */
inline float float_of_half(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 31u) return bits<float>(m ? kNan : sign | 0x7F800000u);
  if (e == 0u) return bits<float>(sign | bits<uint32_t>((float)m * 0x1p-24f));
  return bits<float>(sign | ((e + 112u) << 23) | (m << 13));
}

}  // namespace emu

#endif

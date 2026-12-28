// SPDX-License-Identifier: Apache-2.0
// The unchanged k06_experts.cu with one line fused. Opt-in: include this file where that one would be included.
//
// `sq += acc * acc` in k_expert_reduce has two roundings in the emulator. nvcc 13.0.88 makes one fma.rn.f32 of it. Here
// `acc` is a macro that is itself on every line but that one. There it is a Factor, and all that compiles with two of
// them is adding their product to a float, which is emu::fma_rn. Nothing else in the file changes, and the compiler's
// flags stay as they are.
//
// The line is that of the file with the SHA-256
// e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58. A compiler cannot check a digest, so whoever builds
// with this must. If the line has moved, or is no longer such a sum, this does not compile.
#pragma once
#include "cuda_emu.h"

#ifndef SPARKPLUG_K06_EXPERTS
#define SPARKPLUG_K06_EXPERTS "k06_experts.cu"
#endif

namespace k06_fused {
struct Factor { float v; };
struct Product { float a, b; };
template <int> inline Factor factor(float v) { return {v}; }
inline Product operator*(Factor a, Factor b) { return {a.v, b.v}; }
inline void operator+=(float& sum, Product p) { sum = emu::fma_rn(p.a, p.b, sum); }
enum { kBefore = __COUNTER__ };
}  // namespace k06_fused

#define K06_FUSED_LINE_943 , ::k06_fused::factor<__COUNTER__>(acc)
#define K06_FUSED_SECOND(first, second, ...) second
#define K06_FUSED_PICK(...) K06_FUSED_SECOND(__VA_ARGS__)
#define K06_FUSED_NAME(line) K06_FUSED_PICK(K06_FUSED_LINE_##line, acc, )
#define K06_FUSED_AT(line) K06_FUSED_NAME(line)
#define acc K06_FUSED_AT(__LINE__)
#include SPARKPLUG_K06_EXPERTS
#undef acc
#undef K06_FUSED_AT
#undef K06_FUSED_NAME
#undef K06_FUSED_PICK
#undef K06_FUSED_SECOND
#undef K06_FUSED_LINE_943

static_assert(__COUNTER__ == k06_fused::kBefore + 3, "k06_experts.cu does not have its sum of squares on the pinned line");

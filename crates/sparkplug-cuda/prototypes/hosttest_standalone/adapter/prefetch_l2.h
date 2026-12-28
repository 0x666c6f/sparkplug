// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "emu/cuda_emu.h"

namespace emu {
// For the two pinned asm volatile("prefetch.global.L2 [%0];" ::"l"(pointer))
// sites only. The caller supplies the corresponding global buffer, never a
// cache line size. A hint has no transfer width, result or ordering effect.
struct PrefetchRange {
  const void* base;
  size_t bytes;

  void hint(const void* pointer) const {
    static_assert(sizeof(uintptr_t) == 8, "the l operand needs a 64-bit address");
    const auto lo = uintptr_t(base), at = uintptr_t(pointer), sm = uintptr_t(B.sm);
    if (!B.cur || B.cur->state != RUN || !lo || bytes > UINTPTR_MAX - lo || at < lo || at - lo >= bytes ||
        (B.sm && at >= sm && at - sm < B.sm_cap))
      stop("prefetch.global.L2: outside the bound global buffer");
  }
};
}  // namespace emu

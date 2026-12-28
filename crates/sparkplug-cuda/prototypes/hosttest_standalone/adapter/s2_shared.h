// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "emu/cuda_emu.h"

// Include once in the translation unit containing the S2 storage kernels.
// Their block-local extern declaration must resolve to this same array.
namespace {
constexpr size_t s2_pack_bytes = 2 * 128 * sizeof(uint32_t);
alignas(128) thread_local uint32_t smem[(s2_pack_bytes + 4096) / sizeof(uint32_t)];

inline void bind_s2_shared() {
  if (emu::B.cur) emu::stop("nested S2 binding");
  emu::shared_region(smem, sizeof smem);
}

inline void require_s2_shared() {
  if (emu::B.sm != reinterpret_cast<uint8_t*>(smem) || emu::B.sm_cap != sizeof smem)
    emu::stop("wrong S2 shared region");
}
}  // namespace

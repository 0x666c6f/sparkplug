/* Synthetic shared-memory exchange for tests/barrier.rs. */
#include "cuda_emu.h"

extern "C" void emu_barrier_fixture(bool split) {
  constexpr uint32_t kLanes = 64;
  constexpr size_t kBytes = kLanes * sizeof(uint32_t);
  alignas(128) uint32_t shared[kLanes + 4096 / sizeof(uint32_t)];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(2, kLanes, kBytes, [&] {
    const uint32_t lane = threadIdx.x;
    shared[lane] = blockIdx.x * kLanes + lane;
    if (!split) {
      __syncthreads();
    } else if (lane < 32u) {
      __syncthreads();
    } else {
      __syncthreads();
    }
    const uint32_t peer = lane ^ 32u;
    if (shared[peer] != blockIdx.x * kLanes + peer) emu::stop("the shared-memory exchange read the wrong lane");
  });
}

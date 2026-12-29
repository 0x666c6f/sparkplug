/* cuda_emu.h — enough of CUDA to run a prototype's own kernel source on the CPU.
 *
 * PROTOTYPE, a test aid: no GPU, no CUDA runtime call. See ../../README.md.
 *
 * The .cu file is compiled a second time, by the host compiler, with production's common.cuh: number
 * formats, the Groups view and the launch macros are the real ones. What only a device has is below.
 *
 * A grid runs block by block. A block's threads are fibers; one runs until it reaches a barrier, or a
 * warp instruction (shuffle, ldmatrix, mma, masked match), hands in its operands
 * and yields. Between two barriers the warps run one after the other, in an order drawn anew each time,
 * so that a read of another warp's data without a barrier finds old data in one of the orders. A
 * cp.async leaves a pattern at its destination until the thread waits for it. Shared memory starts as
 * a pattern, and a pattern behind the launch's size must be intact at the end of every block.
 *
 * It stops the process, with a message, on: a warp instruction missing participating lanes, lanes at
 * different instructions, threads missing a block barrier or reaching different ones, shared addresses out
 * of bounds or not aligned as the instruction asks, an __ldg of anything but the call's weights. It does not
 * model time, L2 or the memory order of the device. */
#ifndef SPARKPLUG_CUDA_EMU_H
#define SPARKPLUG_CUDA_EMU_H

#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

#include <functional>
#include <memory>
#include <vector>

#include <cuda_runtime.h> /* include/cuda_runtime.h, not the toolkit's: dim3, uint2 and the like, and the qualifiers */

#include "arith.h"

/* ---- what common.cuh needs declared ---------------------------------------------------------------- */

static inline float __uint_as_float(uint32_t v) { return emu::bits<float>(v); }
static inline uint32_t __float_as_uint(float f) { return emu::bits<uint32_t>(f); }
static inline float __fmul_rn(float a, float b) { return emu::mul_rn(a, b); }
static inline float __fadd_rn(float a, float b) { return emu::add_rn(a, b); }
static inline float __fdiv_rn(float a, float b) { return emu::div_rn(a, b); }
static inline float __fmaf_rn(float a, float b, float c) { return emu::fma_rn(a, b, c); }
#define fmaf __fmaf_rn /* the same instruction to nvcc, and whatever the C library has here */
static inline int __float2int_rn(float x) { return emu::int_rn(x); }
namespace emu {
/* The call's weights, which no kernel writes: all that may be loaded with `.nc` (check_weight). */
void weights(const void* base, size_t bytes);
void check_weight(const void* p, size_t bytes);
}  // namespace emu
template <class T>
static inline T __ldg(const T* p) {
  emu::check_weight(p, sizeof(T));
  return *p;
}
static inline uint64_t __cvta_generic_to_shared(const void* p) { return (uint64_t)(uintptr_t)p; }
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  const uint64_t v = ((uint64_t)y << 32) | x;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)((v >> (8u * ((s >> (4 * i)) & 7u))) & 255u) << (8 * i);
  return r;
}
template <class T>
static inline T min(T a, T b) {
  return b < a ? b : a;
}
template <class T>
static inline T max(T a, T b) {
  return a < b ? b : a;
}
static inline uint32_t min(uint32_t a, uint64_t b) { return b < a ? (uint32_t)b : a; }
static inline int __popc(uint32_t v) { return __builtin_popcount(v); }

/* PTX that is not here: `asm(…)` and `asm volatile(…)`, in common.cuh and in the kernel files behind this one, stop the
 * process where they run. The second stays one statement: an empty asm whose operand does it. */
namespace emu {
[[noreturn]] void stop(const char* what);
[[noreturn]] inline void no_instruction() { stop("an instruction the emulator does not have"); }
}  // namespace emu
#define asm(...) emu::no_instruction()
#define volatile(...) ("" : : "r"((emu::no_instruction(), 0)))

#include "common.cuh"

/* ---- the block ----------------------------------------------------------------------------------------- */

namespace emu {

/* An instruction of a whole warp: each lane's operands, and room for its results. */
struct Lane {
  uint32_t in[16];
  uint32_t out[4];
};
typedef void (*WarpFn)(Lane* const lanes[32]);

struct Copy {
  void* dst;
  const void* src;
  uint32_t bytes, group;
};

enum State { RUN, WARP, MATCH, BLOCK, DONE };

struct Fiber {
  jmp_buf at;
  ucontext_t start;
  std::unique_ptr<char[]> stack;
  bool started = false;
  State state = DONE;
  uint3 tid;
  WarpFn fn = nullptr;
  const void* barrier = nullptr;
  Lane lane;
  std::vector<Copy> copies;
  uint32_t group = 0; /* cp.async groups committed so far */
};

struct Block {
  std::vector<std::unique_ptr<Fiber>> fibers;
  Fiber* cur = nullptr;
  jmp_buf scheduler;
  std::function<void()> body;
  dim3 grid, dims;
  uint3 idx;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  /* The launch's shared memory. */
  uint8_t* sm = nullptr;
  size_t sm_cap = 0, sm_size = 0;
  const uint8_t* weights = nullptr;
  size_t weight_bytes = 0;
};
extern thread_local Block B;

/* Where `extern __shared__` arrays of the kernel file live. */
void shared_region(void* base, size_t capacity);
void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body);
void yield(State s);

inline void block_sync(const void* site) {
  B.cur->barrier = site;
  yield(BLOCK);
}

/* p … p + n lies in the launch's shared memory, at a multiple of `align`. */
inline void check_shared(const void* p, size_t n, size_t align, const char* what) {
  const uint8_t* q = (const uint8_t*)p;
  if (q < B.sm || q + n > B.sm + B.sm_size || ((uintptr_t)(q - B.sm) & (align - 1))) stop(what);
}

inline Lane& warp_op(WarpFn fn, const uint32_t* in, uint32_t n) {
  Fiber* f = B.cur;
  memcpy(f->lane.in, in, 4 * n);
  f->fn = fn;
  yield(WARP);
  return B.cur->lane;
}

inline void copy_async(void* dst, const void* src, uint32_t bytes) {
  check_shared(dst, bytes, bytes, "cp.async: the destination is outside shared memory or not aligned");
  if ((uintptr_t)src & (bytes - 1)) stop("cp.async: the source is not aligned");
  memset(dst, 0xA5, bytes);
  B.cur->copies.push_back({dst, src, bytes, B.cur->group});
}
inline void copies_commit() { B.cur->group++; }
template <int N>
inline void copies_wait() {
  Fiber* f = B.cur;
  size_t keep = 0;
  for (const Copy& c : f->copies) {
    if (c.group + N < f->group) {
      memcpy(c.dst, c.src, c.bytes);
    } else {
      f->copies[keep++] = c;
    }
  }
  f->copies.resize(keep);
}

template <int KIND> /* 0 xor, 1 up */
void shuffle_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t o = l[i]->in[1];
    if (o != l[0]->in[1]) stop("a shuffle's lanes disagree on the offset");
    const uint32_t from = KIND == 0 ? i ^ o : (i >= o ? i - o : i);
    if (from > 31u) stop("a shuffle reads past the warp");
    l[i]->out[0] = l[from]->in[0];
  }
}
inline void ballot_warp(Lane* const l[32]) {
  uint32_t m = 0;
  for (uint32_t i = 0; i < 32; i++) m |= (l[i]->in[0] ? 1u : 0u) << i;
  for (uint32_t i = 0; i < 32; i++) l[i]->out[0] = m;
}
inline void sync_warp(Lane* const[32]) {}

template <int KIND, class T>
inline T shuffle(uint32_t mask, T v, uint32_t o) {
  static_assert(sizeof(T) == 4, "32-bit shuffles");
  if (mask != 0xFFFFFFFFu) stop("a shuffle over part of a warp");
  uint32_t in[2];
  memcpy(in, &v, 4);
  in[1] = o;
  T r;
  memcpy(&r, warp_op(shuffle_warp<KIND>, in, 2).out, 4);
  return r;
}

/* cp.async and ldmatrix.sync.aligned.m8n8.x4.shared.b16: lanes 8r … 8r + 7 give the addresses of the eight
 * 16-byte rows of matrix r; quad g gets of each matrix word t of row g. */
inline void ldmatrix_warp(Lane* const l[32]) {
  const uint8_t* row[32];
  for (uint32_t i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in, 8);
    row[i] = (const uint8_t*)(uintptr_t)p;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&l[i]->out[r], row[8 * r + i / 4] + 4 * (i % 4), 4);
}
inline void ldmatrix_x4(uint32_t r[4], const void* p) {
  /* Check before yielding, while the current fiber is the lane supplying this row. */
  check_shared(p, 16, 16, "ldmatrix: a row is outside shared memory or not aligned");
  const uint64_t a = (uint64_t)(uintptr_t)p;
  uint32_t in[2];
  memcpy(in, &a, 8);
  memcpy(r, warp_op(ldmatrix_warp, in, 2).out, 16);
}

/* mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, by the fragment maps of WEIGHT_FORMAT.md §6.2: the sum
 * of the exact products, rounded once. */
inline void mma_fp16_warp(Lane* const l[32]) {
  double a[16][16], b[8][16];
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t *in = l[t]->in, q = 2 * (t % 4);
    for (uint32_t e = 0; e < 8; e++) a[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = f16_to_f32((uint16_t)(in[4 + e / 2] >> (16 * (e % 2))));
    for (uint32_t e = 0; e < 4; e++) b[t / 4][8 * (e / 2) + q + e % 2] = f16_to_f32((uint16_t)(in[8 + e / 2] >> (16 * (e % 2))));
  }
  for (uint32_t t = 0; t < 32; t++) {
    for (uint32_t e = 0; e < 4; e++) {
      float c;
      memcpy(&c, &l[t]->in[e], 4);
      double s = c;
      for (uint32_t k = 0; k < 16; k++) s += a[t / 4 + 8 * (e / 2)][k] * b[2 * (t % 4) + e % 2][k];
      c = result((float)s);
      memcpy(&l[t]->out[e], &c, 4);
    }
  }
}
inline void mma_fp16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(mma_fp16_warp, in, 10).out, 16);
}

template <class... K, class... A>
void launch(SpkRt*, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  run_grid(grid, block, smem, [&] { kernel(args...); });
}

/* A runtime for launchers: `sms` SMs, nothing of CUDA. Never freed: a test's process is short. */
SpkRt* runtime(int sms);

}  // namespace emu

/* ---- the names device code uses ------------------------------------------------------------------------------ */

#define threadIdx (emu::B.cur->tid)
#define blockIdx (emu::B.idx)
#define gridDim (emu::B.grid)
#define blockDim (emu::B.dims)
/* Each expansion has its own address, shared by every fiber at that site. */
#define __syncthreads()            \
  ([] {                          \
    static const char site = 0;   \
    emu::block_sync(&site);       \
  }())
#define __syncwarp() ((void)emu::warp_op(emu::sync_warp, nullptr, 0))
#define __shfl_xor_sync(mask, v, o) emu::shuffle<0>((mask), (v), (uint32_t)(o))
#define __shfl_up_sync(mask, v, o) emu::shuffle<1>((mask), (v), (uint32_t)(o))
static inline uint32_t __match_any_sync(uint32_t mask, uint32_t value) {
  emu::B.cur->lane.in[0] = mask;
  emu::B.cur->lane.in[1] = value;
  emu::yield(emu::MATCH);
  return emu::B.cur->lane.out[0];
}
static inline uint32_t __ballot_sync(uint32_t mask, bool p) {
  if (mask != 0xFFFFFFFFu) emu::stop("a ballot over part of a warp");
  const uint32_t in = p;
  return emu::warp_op(emu::ballot_warp, &in, 1).out[0];
}

/* common.cuh defines these as PTX; every call below this line is the emulated one. */
namespace emu {
/* The public packing helpers put the first argument in the low half. pack_bf16
 * uses the scalar conversion for a NaN in either lane, retaining its payload.
 * Leave raw pack_bf16_finite and the approximate math instructions trapped. */
inline uint32_t pack_half_pair(float lo, float hi) { return f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16); }
inline uint32_t pack_bfloat_pair(float lo, float hi) { return f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16); }
}  // namespace emu
#define pack_f16 emu::pack_half_pair
#define pack_bf16 emu::pack_bfloat_pair
#define cp_async16(dst, src) emu::copy_async((dst), (src), 16u)
#define cp_async4(dst, src) emu::copy_async((dst), (src), 4u)
#define cp_commit emu::copies_commit
#define cp_wait emu::copies_wait
#define mma_m16n8k16 emu::mma_fp16
#define spk_pdl_entry() ((void)0)
#define spk_pdl_wait() ((void)0)
#define spk_pdl_trigger() ((void)0)
#define spk_prefetch_l2(...) ((void)0)
#define spk_launch emu::launch
#undef SPK_CUDA
#define SPK_CUDA(rt, call) ((void)0)

#endif

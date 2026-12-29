/* cuda_emu.cpp — the scheduler of cuda_emu.h, and the parts of the shim a launcher calls. */
#include "cuda_emu.h"

#include <stdarg.h>

namespace emu {

thread_local Block B;

constexpr size_t kStack = 96u << 10;

[[noreturn]] void stop(const char* what) {
  const Fiber* f = B.cur;
  fprintf(stderr, "cuda_emu: %s (block %u.%u.%u, thread %u, warp %u, lane %u)\n", what, B.idx.x, B.idx.y, B.idx.z, f ? f->tid.x : 0u, f ? f->tid.x / 32u : 0u,
          f ? f->tid.x % 32u : 0u);
  fflush(stderr);
  abort();
}

/* A fiber's stack is reused by the next block: it runs a body, says so, and waits for the next one. */
static void fiber_main() {
  for (;;) {
    B.body();
    if (!B.cur->copies.empty()) stop("a thread ends with a cp.async it never waited for");
    yield(DONE);
  }
}

void yield(State s) {
  Fiber* f = B.cur;
  f->state = s;
  if (_setjmp(f->at) == 0) _longjmp(B.scheduler, 1);
}

static void resume(Fiber* f) {
  B.cur = f;
  f->state = RUN;
  if (_setjmp(B.scheduler) == 0) {
    if (f->started) _longjmp(f->at, 1);
    f->started = true;
    f->stack.reset(new char[kStack]);
    getcontext(&f->start);
    f->start.uc_stack.ss_sp = f->stack.get();
    f->start.uc_stack.ss_size = kStack;
    f->start.uc_link = nullptr;
    makecontext(&f->start, fiber_main, 0);
    setcontext(&f->start);
  }
  B.cur = nullptr;
}

static uint32_t draw(uint32_t n) {
  B.rng ^= B.rng << 13;
  B.rng ^= B.rng >> 7;
  B.rng ^= B.rng << 17;
  return (uint32_t)((B.rng >> 32) % n);
}

/* One warp until every lane is at a block barrier or done. */
static void run_warp(uint32_t w) {
  Fiber* f[32];
  for (uint32_t i = 0; i < 32; i++) f[i] = B.fibers[w * 32 + i].get();
  for (;;) {
    const uint32_t first = draw(32), step = 2u * draw(16) + 1u;
    for (uint32_t i = 0; i < 32; i++) {
      Fiber* g = f[(first + i * step) & 31u];
      if (g->state == RUN) resume(g);
    }
    // K11 ballots before a masked match. Other lanes may already be at the next ballot or barrier.
    // Resume only the matching lanes, leaving the full-warp checks below unchanged.
    uint32_t matching = 0;
    for (uint32_t i = 0; i < 32; i++)
      if (f[i]->state == MATCH) matching |= 1u << i;
    if (matching) {
      for (uint32_t i = 0; i < 32; i++) {
        if (f[i]->state != MATCH) continue;
        B.cur = f[i];
        if (f[i]->lane.in[0] != matching) stop("the match mask disagrees with the participating lanes");
        uint32_t peers = 0;
        for (uint32_t j = 0; j < 32; j++)
          if ((matching & (1u << j)) && f[j]->lane.in[1] == f[i]->lane.in[1]) peers |= 1u << j;
        f[i]->lane.out[0] = peers;
        f[i]->state = RUN;
      }
      B.cur = nullptr;
      continue;
    }
    uint32_t at = 0;
    for (uint32_t i = 0; i < 32; i++) at += f[i]->state == WARP;
    if (at == 0) return;
    for (uint32_t i = 0; i < 32; i++) {
      B.cur = f[i];
      if (f[i]->state != WARP) stop("a warp instruction this lane does not take part in");
      if (f[i]->fn != f[0]->fn) stop("the lanes of a warp are at different instructions");
    }
    Lane* lanes[32];
    for (uint32_t i = 0; i < 32; i++) lanes[i] = &f[i]->lane;
    f[0]->fn(lanes);
    for (uint32_t i = 0; i < 32; i++) f[i]->state = RUN;
    B.cur = nullptr;
  }
}

void shared_region(void* base, size_t capacity) {
  B.sm = (uint8_t*)base;
  B.sm_cap = capacity;
}

void weights(const void* base, size_t bytes) {
  B.weights = (const uint8_t*)base;
  B.weight_bytes = bytes;
}

/* The wait for the kernel before (spk_pdl_wait) does not order an `.nc` load: of what a kernel wrote it can bring what was
 * there before (kernels/common.cuh, "launch plumbing"). */
void check_weight(const void* p, size_t bytes) {
  const uint8_t* q = (const uint8_t*)p;
  if (q < B.weights || q + bytes > B.weights + B.weight_bytes) stop("an __ldg of what is no weight: a kernel may have written it, and takes a plain load");
}

void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) {
  const uint32_t threads = dims.x * dims.y * dims.z, warps = threads / 32u;
  B.cur = nullptr;
  B.idx = {0, 0, 0};
  if (threads == 0 || threads % 32u || dims.y != 1 || dims.z != 1) stop("blocks are whole warps in x");
  constexpr size_t kGuard = 4096;
  if (smem > 101376u) stop("more shared memory than a block of the device may have");
  if (smem + kGuard > B.sm_cap) stop("the test's shared region is too small");
  while (B.fibers.size() < threads) B.fibers.emplace_back(new Fiber);
  B.grid = grid;
  B.dims = dims;
  B.sm_size = smem;
  B.body = std::move(body);
  std::vector<uint32_t> order(warps);
  for (uint32_t i = 0; i < warps; i++) order[i] = i;
  for (B.idx.z = 0; B.idx.z < grid.z; B.idx.z++)
    for (B.idx.y = 0; B.idx.y < grid.y; B.idx.y++)
      for (B.idx.x = 0; B.idx.x < grid.x; B.idx.x++) {
        memset(B.sm, 0xCD, smem);
        memset(B.sm + smem, 0x5A, kGuard);
        for (uint32_t t = 0; t < threads; t++) {
          Fiber* f = B.fibers[t].get();
          f->tid = {t, 0, 0};
          f->state = RUN;
          f->group = 0;
        }
        for (;;) {
          for (uint32_t i = warps; i > 1; i--) std::swap(order[i - 1], order[draw(i)]);
          for (uint32_t w : order) run_warp(w);
          uint32_t waiting = 0, done = 0;
          for (uint32_t t = 0; t < threads; t++) (B.fibers[t]->state == BLOCK ? waiting : done)++;
          if (waiting == 0) break;
          if (done != 0) stop("some threads left the kernel, others wait at a barrier");
          const void* site = B.fibers[0]->barrier;
          for (uint32_t t = 0; t < threads; t++) {
            Fiber* f = B.fibers[t].get();
            if (f->barrier != site) {
              B.cur = f;
              stop("threads of a block are at different barriers");
            }
            f->state = RUN;
          }
        }
        for (size_t i = 0; i < kGuard; i++)
          if (B.sm[smem + i] != 0x5A) stop("a write past the block's shared memory");
      }
}

SpkRt* runtime(int sms) {
  SpkRt* rt = new SpkRt();
  rt->sm_count = sms;
  rt->expert_next = calloc(4, SPK_EXPERT_NEXT_BYTES);
  return rt;
}

}  // namespace emu

SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  va_list v;
  va_start(v, fmt);
  if (rt) vsnprintf(rt->err, sizeof rt->err, fmt, v);
  va_end(v);
  return st;
}

SpkStatus spk_launched(SpkRt*, const char*) { return SPK_OK; }

extern "C" SpkRt* emu_runtime(int sms) { return emu::runtime(sms); }
extern "C" const char* emu_last_error(const SpkRt* rt) { return rt->err; }

/* The scalar instructions by the names the kernels call them by, FP32 as its bits (tests/arith.rs). */
extern "C" {
uint32_t emu_div(uint32_t a, uint32_t b) { return __float_as_uint(__fdiv_rn(__uint_as_float(a), __uint_as_float(b))); }
uint32_t emu_fma(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fmaf_rn(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_fmaf(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(fmaf(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_mul_add(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fadd_rn(__fmul_rn(__uint_as_float(a), __uint_as_float(b)), __uint_as_float(c))); }
int32_t emu_float2int(uint32_t v) { return __float2int_rn(__uint_as_float(v)); }
uint16_t emu_float2half(uint32_t v) { return f32_to_f16(__uint_as_float(v)); }
uint32_t emu_half2float(uint16_t h) { return __float_as_uint(f16_to_f32(h)); }
uint32_t emu_pack_f16(uint32_t lo, uint32_t hi) { return pack_f16(__uint_as_float(lo), __uint_as_float(hi)); }
uint32_t emu_pack_bf16(uint32_t lo, uint32_t hi) { return pack_bf16(__uint_as_float(lo), __uint_as_float(hi)); }
}

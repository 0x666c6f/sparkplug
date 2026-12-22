/* The scheduler behind cuda_emu.h: fibers, barriers, the meetings of a warp, the tensor core. */
#include "cuda_emu.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#if !defined(__aarch64__)
#include <ucontext.h>
#endif

dim3 threadIdx, blockIdx, gridDim, blockDim;

namespace emu {

Config cfg;
std::vector<Launch> launches;
std::vector<Watch> watches;

void fail(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "emulator: block %u, thread %u: ", blockIdx.x, threadIdx.x);
  vfprintf(stderr, fmt, ap);
  fprintf(stderr, "\n");
  va_end(ap);
  exit(70);
}

/* ---- fibers ----------------------------------------------------------------------------------- */

#if defined(__aarch64__)
struct Context { void* sp = nullptr; };
/* Saves what a call has to keep (x19–x30, d8–d15) on the stack and continues on another one. */
extern "C" void emu_switch(void** save, void* to);
asm(R"(
  .text
  .align 4
  .globl emu_switch
  .type emu_switch, %function
emu_switch:
  sub sp, sp, #160
  stp x19, x20, [sp]
  stp x21, x22, [sp, #16]
  stp x23, x24, [sp, #32]
  stp x25, x26, [sp, #48]
  stp x27, x28, [sp, #64]
  stp x29, x30, [sp, #80]
  stp d8, d9, [sp, #96]
  stp d10, d11, [sp, #112]
  stp d12, d13, [sp, #128]
  stp d14, d15, [sp, #144]
  mov x9, sp
  str x9, [x0]
  mov sp, x1
  ldp x19, x20, [sp]
  ldp x21, x22, [sp, #16]
  ldp x23, x24, [sp, #32]
  ldp x25, x26, [sp, #48]
  ldp x27, x28, [sp, #64]
  ldp x29, x30, [sp, #80]
  ldp d8, d9, [sp, #96]
  ldp d10, d11, [sp, #112]
  ldp d12, d13, [sp, #128]
  ldp d14, d15, [sp, #144]
  add sp, sp, #160
  ret
  .size emu_switch, .-emu_switch
)");
static void go(Context& from, Context& to) { emu_switch(&from.sp, to.sp); }
static void start_at(Context& c, char* stack, size_t bytes, void (*entry)()) {
  uint64_t* frame = (uint64_t*)((uintptr_t)(stack + bytes) & ~(uintptr_t)15) - 20;
  memset(frame, 0, 160);
  frame[11] = (uint64_t)entry; /* x30: where emu_switch returns to */
  c.sp = frame;
}
#else
struct Context { ucontext_t u; };
static void go(Context& from, Context& to) { swapcontext(&from.u, &to.u); }
static void start_at(Context& c, char* stack, size_t bytes, void (*entry)()) {
  getcontext(&c.u);
  c.u.uc_stack.ss_sp = stack;
  c.u.uc_stack.ss_size = bytes;
  c.u.uc_link = nullptr;
  makecontext(&c.u, entry, 0);
}
#endif

/* ---- state -------------------------------------------------------------------------------------- */

constexpr size_t kStack = 48 * 1024, kGuard = 4096;
constexpr uint32_t kStackMark = 0x57ACED01u, kGuardWord = 0x7FA5C3E1u; /* the latter: NaNs as FP32 and as two FP16, a wild index */

enum State : uint8_t { RUNS, MEETS, AT_BARRIER, DONE };
struct Copy { uint32_t offset, bytes, from_src; const void* src; int group; };
struct Thread {
  Context ctx;
  State state;
  std::vector<Copy> copies;
  int groups;
};
/* A shuffle or an MMA of a warp: its lanes leave their words, the last one works for all. */
struct Meeting {
  int came = 0, kind = 0;
  uint32_t in[32][10];
  uint32_t out[32][4];
};
struct Block {
  dim3 idx;
  std::vector<char> stacks, shared;
  std::vector<Thread> threads;
  std::vector<Meeting> warps;
  uint32_t waiting = 0, left = 0;
  std::vector<uint32_t> order; /* the warps between two barriers, and … */
  uint32_t ran = 0;            /* … how many of them have run */
  uint64_t wakes = 0;          /* the turn a pause ends at */
};

static Context scheduler;
static Block* block;
static Thread* self;
static const std::function<void()>* body;
static uint64_t rng_state = 1;

static uint32_t random_below(uint32_t n) {
  rng_state ^= rng_state << 13, rng_state ^= rng_state >> 7, rng_state ^= rng_state << 17;
  return (uint32_t)((rng_state >> 32) % n);
}

static void park(State s) {
  self->state = s;
  go(self->ctx, scheduler);
}

static void thread_main() {
  (*body)();
  self->state = DONE;
  block->left--;
  go(self->ctx, scheduler);
  abort();
}

char* smem() { return block->shared.data() + kGuard; }

void barrier() {
  block->waiting++;
  park(AT_BARRIER);
}

/* ---- the meetings of a warp ----------------------------------------------------------------------- */

static void run_mma(Meeting& m) {
  float a[16][16], b[16][8], c[16][8];
  auto half_of = [](uint32_t w, int i) { return (float)bits<half>((uint16_t)(w >> (16 * i))); };
  for (int k = 0; k < 16; k++) {
    for (int i = 0; i < 16; i++) a[i][k] = half_of(m.in[4 * (i % 8) + k % 8 / 2][2 * (k / 8) + i / 8], k % 2);
    for (int j = 0; j < 8; j++) b[k][j] = half_of(m.in[4 * j + k % 8 / 2][4 + k / 8], k % 2);
  }
  for (int l = 0; l < 32; l++)
    for (int e = 0; e < 4; e++) c[l / 4 + 8 * (e / 2)][2 * (l % 4) + e % 2] = bits<float>(m.in[l][6 + e]);
  if (cfg.rounding == 0) {
    for (int i = 0; i < 16; i++)
      for (int k = 0; k < 16; k++)
        for (int j = 0; j < 8; j++) c[i][j] += a[i][k] * b[k][j];
  } else if (cfg.rounding == 1) {
    for (int i = 0; i < 16; i++) {
      double s[8];
      for (int j = 0; j < 8; j++) s[j] = c[i][j];
      for (int k = 0; k < 16; k++)
        for (int j = 0; j < 8; j++) s[j] += (double)a[i][k] * b[k][j];
      for (int j = 0; j < 8; j++) c[i][j] = (float)s[j];
    }
  } else {
    for (int i = 0; i < 16; i++) {
      float s[16][8];
      for (int k = 0; k < 16; k++)
        for (int j = 0; j < 8; j++) s[k][j] = a[i][k] * b[k][j];
      for (int n = 8; n > 0; n /= 2)
        for (int k = 0; k < n; k++)
          for (int j = 0; j < 8; j++) s[k][j] += s[k + n][j];
      for (int j = 0; j < 8; j++) c[i][j] += s[0][j];
    }
  }
  for (int l = 0; l < 32; l++)
    for (int e = 0; e < 4; e++) m.out[l][e] = bits<uint32_t>(c[l / 4 + 8 * (e / 2)][2 * (l % 4) + e % 2]);
}

static const uint32_t* meet(int kind, const uint32_t* words, int n) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  Meeting& m = block->warps[warp];
  if (m.came == 0) m.kind = kind;
  if (m.kind != kind) fail("a warp diverged: some lanes are in a shuffle, others in an MMA");
  memcpy(m.in[lane], words, 4 * n);
  if (++m.came < 32) {
    park(MEETS);
  } else {
    if (kind == 1) {
      run_mma(m);
    } else {
      for (int l = 0; l < 32; l++) m.out[l][0] = m.in[m.in[l][1]][0];
    }
    m.came = 0;
    for (int l = 0; l < 32; l++) block->threads[warp * 32 + l].state = RUNS;
  }
  return m.out[lane];
}

uint32_t shuffle(uint32_t v, uint32_t from_lane) {
  const uint32_t w[2] = {v, from_lane};
  return meet(0, w, 2)[0];
}

void mma(float* c[4], const uint32_t a[4], const uint32_t b[2], const float in[4]) {
  uint32_t w[10] = {a[0], a[1], a[2], a[3], b[0], b[1]};
  for (int e = 0; e < 4; e++) w[6 + e] = bits<uint32_t>(in[e]);
  const uint32_t* out = meet(1, w, 10);
  for (int e = 0; e < 4; e++) *c[e] = bits<float>(out[e]);
}

/* ---- cp.async --------------------------------------------------------------------------------------- */

void cp_async(uint32_t shared_offset, const void* src, uint32_t bytes, uint32_t from_src) {
  if (shared_offset + (size_t)bytes > block->shared.size() - 2 * kGuard || shared_offset % bytes) fail("cp.async to shared byte %u", shared_offset);
  if (from_src > bytes || (from_src && (uintptr_t)src % bytes)) fail("cp.async of %u bytes from a misaligned address", bytes);
  self->copies.push_back({shared_offset, bytes, from_src, src, self->groups});
}
void cp_commit() { self->groups++; }
void cp_wait(int groups) {
  size_t kept = 0;
  for (const Copy& c : self->copies) {
    if (c.group < self->groups - groups) {
      memset(smem() + c.offset, 0, c.bytes);
      if (c.from_src) {
        loaded(c.src, c.from_src);
        memcpy(smem() + c.offset, c.src, c.from_src);
      }
    } else {
      self->copies[kept++] = c;
    }
  }
  self->copies.resize(kept);
}

/* ---- weights read ----------------------------------------------------------------------------------- */

void watch(const char* name, const void* base, uint64_t bytes) {
  if ((uintptr_t)base % 128) fail("the watched range %s does not start on a line", name);
  watches.push_back({name, (const uint8_t*)base, bytes, std::vector<bool>((bytes + 127) / 128)});
}
void loaded(const void* p, size_t bytes) {
  for (Watch& w : watches) {
    const uint64_t at = (uint64_t)((const uint8_t*)p - w.base);
    if ((const uint8_t*)p < w.base || at >= w.bytes) continue;
    if (at + bytes > w.bytes) fail("a load runs past the end of %s", w.name);
    w.loads++;
    for (uint64_t l = at / 128; l <= (at + bytes - 1) / 128; l++) w.lines[l] = true;
  }
}

/* ---- a launch ------------------------------------------------------------------------------------------ */

static void shuffle_order(std::vector<uint32_t>& v) {
  for (uint32_t i = (uint32_t)v.size(); i > 1; i--) std::swap(v[i - 1], v[random_below(i)]);
}

static void put_on_device(Block& b, uint32_t index, uint32_t n_threads, size_t smem_bytes) {
  b.idx = dim3(index % gridDim.x, index / gridDim.x % gridDim.y, index / gridDim.x / gridDim.y);
  b.stacks.resize(n_threads * kStack);
  b.shared.resize(2 * kGuard + (smem_bytes + 3) / 4 * 4);
  for (size_t i = 0; i + 4 <= b.shared.size(); i += 4) memcpy(&b.shared[i], &kGuardWord, 4);
  b.threads = std::vector<Thread>(n_threads);
  b.warps.assign((n_threads + 31) / 32, Meeting{});
  for (uint32_t t = 0; t < n_threads; t++) {
    char* stack = &b.stacks[t * kStack];
    memcpy(stack, &kStackMark, 4);
    b.threads[t].state = RUNS;
    b.threads[t].groups = 0;
    start_at(b.threads[t].ctx, stack, kStack, thread_main);
  }
  b.waiting = 0;
  b.left = n_threads;
  b.order.resize(b.warps.size());
  for (uint32_t i = 0; i < b.order.size(); i++) b.order[i] = i;
  b.ran = 0;
  b.wakes = 0;
}

static void take_off(Block& b, size_t smem_bytes) {
  block = &b;
  blockIdx = b.idx;
  const size_t n = b.shared.size();
  for (size_t i = 0; i < n; i += 4)
    if ((i < kGuard || i >= n - kGuard) && memcmp(&b.shared[i], &kGuardWord, 4)) fail("wrote shared byte %ld of %zu", (long)i - (long)kGuard, smem_bytes);
  for (size_t t = 0; t < b.threads.size(); t++) {
    if (memcmp(&b.stacks[t * kStack], &kStackMark, 4)) fail("a fiber's stack is too small");
    if (!b.threads[t].copies.empty()) fail("a cp.async nobody waited for");
  }
}

/* Runs a block's warps to its next barrier, or to their end. One turn in four stops before the last of them,
 * and other blocks see what a part of the block has done. */
static void turn(Block& b, std::vector<uint32_t>& lanes) {
  block = &b;
  blockIdx = b.idx;
  const uint32_t n = (uint32_t)b.order.size();
  if (b.ran == 0) shuffle_order(b.order);
  shuffle_order(lanes);
  for (const uint32_t until = random_below(4) ? n : b.ran + 1 + random_below(n - b.ran); b.ran < until; b.ran++) {
    const uint32_t w = b.order[b.ran];
    bool ran = true;
    while (ran) {
      ran = false;
      for (uint32_t l : lanes) {
        const uint32_t t = 32 * w + l;
        if (t >= b.threads.size() || b.threads[t].state != RUNS) continue;
        self = &b.threads[t];
        threadIdx.x = t;
        ran = true;
        go(scheduler, self->ctx);
      }
    }
    if (b.warps[w].came) fail("a warp diverged: %d of 32 lanes met", b.warps[w].came);
  }
  if (b.ran < n) return;
  b.ran = 0;
  if (b.waiting != b.left) fail("%u threads wait at a barrier, %u are left", b.waiting, b.left);
  b.waiting = 0;
  for (Thread& t : b.threads)
    if (t.state == AT_BARRIER) t.state = RUNS;
}

void launch(dim3 grid, dim3 blk, size_t smem_bytes, const std::function<void()>& f) {
  const uint32_t n = grid.x * grid.y * grid.z, n_threads = blk.x * blk.y * blk.z;
  if (n == 0 || n_threads == 0 || blk.y != 1 || blk.z != 1) fail("a launch of %u blocks of %u threads", n, n_threads);
  launches.push_back({n, n_threads, smem_bytes});
  gridDim = grid;
  blockDim = blk;
  body = &f;
  rng_state = 0x9E3779B97F4A7C15ull * (cfg.seed + 1000003ull * launches.size()) | 1;
  std::vector<uint32_t> lanes(32);
  for (uint32_t i = 0; i < 32; i++) lanes[i] = i;
  static std::vector<Block> places;
  if (places.size() < (size_t)cfg.resident) places.resize(cfg.resident);
  std::vector<uint32_t> on; /* the places in use */
  uint32_t next = 0;
  for (uint32_t i = 0; i < (uint32_t)cfg.resident && next < n; i++) {
    put_on_device(places[i], next++, n_threads, smem_bytes);
    on.push_back(i);
  }
  for (uint64_t now = 1; !on.empty(); now++) {
    uint32_t i = random_below((uint32_t)on.size());
    if (cfg.pauses) { /* the next one that is awake, or the first to wake */
      for (uint32_t k = 0; k < on.size() && places[on[i]].wakes > now; k++) i = (i + 1) % (uint32_t)on.size();
      for (uint32_t k = 0; places[on[i]].wakes > now && k < on.size(); k++)
        if (places[on[k]].wakes < places[on[i]].wakes) i = k;
      now = max(now, places[on[i]].wakes);
    }
    Block& b = places[on[i]];
    turn(b, lanes);
    if (cfg.pauses && random_below(1000) < (uint32_t)cfg.pauses) b.wakes = now + 1 + random_below(1u << random_below(14));
    if (b.left) continue;
    take_off(b, smem_bytes);
    if (next < n) {
      put_on_device(b, next++, n_threads, smem_bytes);
    } else {
      on.erase(on.begin() + i);
    }
  }
}

}  // namespace emu

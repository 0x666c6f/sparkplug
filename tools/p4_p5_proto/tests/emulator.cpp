/* emulator.cpp — whether the emulator is worth believing: what it must catch, and main's own kernels, which
 * must come out near the definition and agree with each other where the device's do. */
#include "harness.h"

#include <signal.h>
#include <sys/wait.h>

/* What must run to its end, and what must be stopped: by the emulator (status 70) or by a CHECK of the harness (1), and
 * for the reason it is there for. A crash is neither. */
static void passes(const char* what, const std::function<void()>& body) {
  const End end = end_of(body);
  CHECK(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 0, "%s did not pass: status %#x, %s", what, end.status, end.said.c_str());
}
static void stops(int status, const char* what, const char* why, const std::function<void()>& body) {
  const End end = end_of(body);
  CHECK(WIFEXITED(end.status) && WEXITSTATUS(end.status) == status && end.said.find(why) != end.said.npos, "%s: status %#x and not %d with \"%s\", %s", what, end.status, status, why, end.said.c_str());
}

/* Every thread of a grid runs once and knows which one it is. A block has one dimension, a grid up to three. */
static void who_is_who() {
  const uint32_t blocks = 3 * 4 * 2, threads = 64;
  std::vector<uint32_t> ran(blocks * threads);
  uint32_t strange = 0;
  emu::launch(dim3(3, 4, 2), dim3(threads), 4, [&] {
    ran[((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x]++;
    strange += threadIdx.y != 0 || threadIdx.z != 0 || blockDim.y != 1 || blockDim.z != 1;
  });
  CHECK(std::count(ran.begin(), ran.end(), 1u) == blocks * threads, "not every thread ran once");
  CHECK(strange == 0, "%u of %u threads have a y or a z other than 0, or a block that has more than one", strange, blocks * threads);
  ok("the %u threads of a grid of 3 × 4 × 2 blocks run once each, as threads of blocks of one dimension", blocks * threads);
}

static void prefill_instructions() {
  const float mag[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  auto value = [&](uint32_t x) { return x & 8 ? -mag[x & 7] : mag[x & 7]; };
  for (uint32_t b = 0; b < 256; b++)
    CHECK(emu::e2m1x2(0x123400u | b) == emu::f16x2(value(b >> 4), value(b)), "E2M1 pair %u", b);

  emu::launch(dim3(1), dim3(32), 256, [] {
    const uint32_t l = threadIdx.x;
    uint32_t* s = (uint32_t*)emu::smem();
    s[l] = l;
    s[l + 32] = l + 32;
    __syncthreads();
    uint32_t a, b;
    emu::ldmatrix_x2(a, b, l < 16 ? (l ^ 5u) * 16 : ~0u);
    CHECK(a == (l ^ 20u) && b == (l ^ 20u) + 32, "ldmatrix lane %u: %u, %u", l, a, b);
  });
  for (uint32_t offset : {4u, 256u})
    stops(70, "invalid row", "ldmatrix row", [=] {
      emu::launch(dim3(1), dim3(32), 256, [=] {
        uint32_t a, b;
        emu::ldmatrix_x2(a, b, threadIdx.x == 15 ? offset : 0);
      });
    });
  ok("all E2M1 pairs and both matrices of ldmatrix.x2, including rejected row addresses");
}

/* A block of 256 threads that reads what its neighbours wrote. */
static uint32_t neighbours(uint32_t seed, bool with_barrier) {
  emu::cfg.seed = seed;
  uint32_t wrong = 0;
  emu::launch(dim3(4), dim3(256), 1024, [&] {
    uint32_t* const s = (uint32_t*)emu::smem();
    s[threadIdx.x] = threadIdx.x;
    if (with_barrier) __syncthreads();
    if (s[(threadIdx.x + 100u) % 256u] != (threadIdx.x + 100u) % 256u) wrong++;
    __syncthreads();
  });
  return wrong;
}

/* Takes more of a stack than there is. A function of its own: its caller would take the room before it does anything. */
__attribute__((noinline)) static void deep() {
  volatile char room[emu::kStack];
  for (size_t i = 0; i < sizeof room; i++) room[i] = 0;
}

/* What a kernel can do wrong within a warp or a block. */
static void broken_kernels() {
  const auto shuffle = [] { (void)__shfl_xor_sync(~0u, 1u, 1u); };
  passes("a sound kernel", [=] { emu::launch(dim3(2), dim3(64), 4, shuffle); });
  stops(70, "a warp that diverged at a shuffle", "a warp diverged: 31 of 32 lanes of warp 1 met", [=] {
    emu::launch(dim3(1), dim3(64), 4, [=] {
      if (threadIdx.x != 37) shuffle();
    });
  });
  stops(70, "a warp in two places", "some lanes are in a shuffle, others in an MMA", [=] {
    emu::launch(dim3(1), dim3(32), 4, [=] {
      float c = 0;
      float* to[4] = {&c, &c, &c, &c};
      const uint32_t w[4] = {};
      const float in[4] = {};
      if (threadIdx.x < 16) shuffle();
      else emu::mma(to, w, w, in);
    });
  });
  stops(70, "half a warp in a shuffle", "a warp diverged: 16 of 32 lanes of warp 1 met", [=] { emu::launch(dim3(1), dim3(48), 4, shuffle); });
  passes("a thread that has ended, which does not hold up a barrier on the device either", [] {
    emu::launch(dim3(1), dim3(64), 4, [] {
      if (threadIdx.x != 5) __syncthreads();
    });
  });
  stops(70, "a deep stack", "a fiber's stack is too small", [] {
    emu::launch(dim3(1), dim3(32), 4, [] {
      if (threadIdx.x != 31) return;
      __syncthreads(); /* the others have ended, and nobody needs the stack below this one */
      deep();
    });
  });
  uint32_t seen = 0;
  for (uint32_t seed = 1; seed <= 8; seed++) {
    CHECK(neighbours(seed, true) == 0, "a barrier did not hold");
    seen += neighbours(seed, false) != 0;
  }
  CHECK(seen == 8, "a missing barrier shows for %u of 8 seeds", seen);
  ok("a warp that diverges, a stack that overflows and a missing barrier are seen");
}

/* What it can do wrong with memory. */
static void broken_accesses() {
  alignas(128) static uint32_t words[32];
  for (uint32_t i = 0; i < 32; i++) words[i] = 1000 + i;
  const auto writes = [](size_t smem_bytes, int at) {
    return [=] { emu::launch(dim3(1), dim3(32), smem_bytes, [=] { emu::smem()[at] = 0; }); };
  };
  passes("the last byte of shared memory", writes(126, 125));
  stops(70, "a byte past shared memory", "wrote shared byte 126 of 126", writes(126, 126));
  stops(70, "a byte before it", "wrote shared byte -1 of 126", writes(126, -1));
  const auto copies = [](uint32_t to, const void* from, uint32_t bytes, uint32_t from_src) {
    return [=] {
      emu::launch(dim3(1), dim3(32), 124, [=] {
        emu::cp_async(to, from, bytes, from_src);
        emu::cp_commit(), emu::cp_wait(0);
      });
    };
  };
  passes("the last word that cp.async can reach", copies(120, words, 4, 4));
  passes("a cp.async that only makes zeros, from nowhere", copies(96, (const char*)words + 1, 16, 0));
  stops(70, "a cp.async past shared memory", "cp.async of 16 bytes to shared byte 112 of 124", copies(112, words, 16, 16));
  stops(70, "a cp.async to half a word", "cp.async of 4 bytes to shared byte 2 of 124", copies(2, words, 4, 4));
  stops(70, "a cp.async of more than it copies", "cp.async of 4 bytes that takes 16 from its source", copies(0, words, 4, 16));
  stops(70, "a cp.async from half a word", "cp.async of 4 bytes from 0x", copies(0, (const char*)words + 2, 4, 4));
  stops(70, "a cp.async nobody waits for", "a cp.async nobody waited for", [] { emu::launch(dim3(1), dim3(32), 128, [] { emu::cp_async(4u * threadIdx.x, &words[threadIdx.x], 4, 4); }); });
  stops(70, "a cp.async whose group is not the one waited for", "a cp.async nobody waited for", [] {
    emu::launch(dim3(1), dim3(32), 128, [] {
      emu::cp_async(4u * threadIdx.x, &words[threadIdx.x], 4, 4);
      emu::cp_commit(), emu::cp_wait(1);
    });
  });
  /* What a thread finds before it waits is garbage, and behind the wait its data. */
  uint32_t early = 0, late = 0;
  emu::launch(dim3(3), dim3(32), 128, [&] {
    const uint32_t* const mine = (const uint32_t*)emu::smem() + threadIdx.x;
    emu::cp_async(4u * threadIdx.x, &words[threadIdx.x], 4, 4);
    emu::cp_commit();
    early += *mine == words[threadIdx.x];
    emu::cp_wait(0);
    late += *mine == words[threadIdx.x];
  });
  CHECK(early == 0 && late == 96, "of 96 words of cp.async %u were there before the wait and %u behind it", early, late);

  const auto loads = [](auto* p) { return [=] { emu::launch(dim3(1), dim3(1), 4, [=] { (void)__ldg(p); }); }; };
  passes("a load of a line's last 16 bytes", loads((const uint4*)&words[28]));
  stops(70, "16 bytes from the middle of 16", "a load of 16 bytes at 0x", loads((const uint4*)&words[2]));
  stops(70, "a word from the middle of a word", "a load of 4 bytes at 0x", loads((const uint32_t*)((const char*)words + 2)));
  stops(70, "a load past a watched range", "a load runs past the end of words", [=] {
    emu::watch("words", words, 120);
    loads((const uint4*)&words[28])();
  });
  stops(1, "a byte past a buffer", "something wrote byte 100 of a buffer of 100", [] { Memory(100).as()[100] = 0; });
  stops(1, "a byte before it", "something wrote byte -1 of a buffer of 100", [] { Memory(100).as()[-1] = 0; });
  stops(1, "a byte a row of h past it", "something wrote byte 8292 of a buffer of 100", [] { Memory(100).as()[100 + kMid * 2] = 0; });
  ok("a write past shared memory or a buffer, a load off its boundary, and a cp.async that is misplaced, forgotten or used before it is there are seen");
}

/* Launches the device would refuse. */
static void nothing() {}
static void broken_launches() {
  const auto launch = [](dim3 grid, dim3 block, size_t smem_bytes) {
    return [=] { emu::launch(grid, block, smem_bytes, nothing); };
  };
  passes("the most threads and shared memory a block can have", launch(dim3(1), dim3(1024), 101376));
  stops(70, "no blocks", "a launch of 0 × 1 × 1 blocks of 32 × 1 × 1 threads", launch(dim3(0), dim3(32), 4));
  stops(70, "2^32 blocks", "a launch of 65536 × 256 × 256 blocks", launch(dim3(65536, 256, 256), dim3(32), 4));
  stops(70, "no threads", "blocks of 0 × 1 × 1 threads", launch(dim3(1), dim3(0), 4));
  stops(70, "too many threads", "blocks of 1025 × 1 × 1 threads", launch(dim3(1), dim3(1025), 4));
  stops(70, "too much shared memory", "a launch with 101377 bytes of shared memory", launch(dim3(1), dim3(32), 101377));
  const auto bounds = [](uint32_t threads) {
    return [=] { emu::launch(dim3(1), dim3(threads), 4, [] { emu::launch_bounds(128); }); };
  };
  passes("as many threads as __launch_bounds__ says", bounds(128));
  stops(70, "more threads than __launch_bounds__ says", "160 threads a block, and __launch_bounds__(128)", bounds(160));

  const auto ask = [](int allowed, size_t smem_bytes) {
    return [=] {
      if (allowed) CHECK(cudaFuncSetAttribute(nothing, cudaFuncAttributeMaxDynamicSharedMemorySize, allowed) == cudaSuccess, "%d bytes were not allowed", allowed);
      cudaLaunchConfig_t c = {};
      c.gridDim = dim3(1), c.blockDim = dim3(32), c.dynamicSmemBytes = smem_bytes;
      CHECK(cudaLaunchKernelEx(&c, nothing) == cudaSuccess, "a launch failed");
    };
  };
  passes("48 KB of shared memory, unasked", ask(0, 49152));
  passes("more of it, once it is allowed", ask(98304, 98304));
  stops(70, "more than 48 KB, unasked", "49153 bytes of shared memory a block, of a kernel that may have 49152", ask(0, 49153));
  stops(70, "more than was allowed", "98305 bytes of shared memory a block, of a kernel that may have 98304", ask(98304, 98305));
  CHECK(cudaFuncSetAttribute(nothing, cudaFuncAttributeMaxDynamicSharedMemorySize, 101377) == cudaErrorInvalidValue, "more shared memory was allowed than there is");

  char from[8] = {1, 2, 3, 4, 5, 6, 7, 8}, to[8] = {};
  CHECK(cudaMemcpy2DAsync(to, 4, from, 3, 4, 2, cudaMemcpyDeviceToDevice, nullptr) == cudaErrorInvalidPitchValue && !to[0], "rows of 4 bytes, 3 bytes apart, were copied");
  CHECK(cudaMemcpy2DAsync(to, 4, from, 3, 2, 2, cudaMemcpyDeviceToDevice, nullptr) == cudaSuccess && to[1] == 2 && to[2] == 0 && to[4] == 4, "a 2D copy");

  const auto configured = [=](int emu::Config::* what, int value) {
    return [=] {
      emu::cfg.*what = value;
      launch(dim3(1), dim3(32), 4)();
    };
  };
  stops(70, "no resident block: nothing would run", "0 resident blocks", configured(&emu::Config::resident, 0));
  stops(70, "a rounding there is not", "rounding 3", configured(&emu::Config::rounding, 3));
  stops(70, "too many pauses", "1001 pauses in 1,000 turns", configured(&emu::Config::pauses, 1001));
  ok("a launch with a grid, a block or shared memory that the device does not take is stopped");
}

/* Parts that fail must fail the test, also for a parent that ignores SIGCHLD. */
static void parts_that_fail() {
  const auto with = [](void (*part)()) {
    return [=] {
      signal(SIGCHLD, SIG_IGN);
      parallel({nothing, part, nothing});
    };
  };
  passes("parts that pass", with(nothing));
  stops(1, "a part that fails", "FAILED", with([] { CHECK(false, "as it should"); }));
  stops(1, "a part that is killed", "a part ended with signal 9", with([] { raise(SIGKILL); }));
  const std::string said = end_of([] {
                             setenv("P4P5_JOBS", "1", 1); /* the others begin after it has ended */
                             parallel({[] { raise(SIGKILL); }, nothing, nothing});
                           }).said;
  CHECK(said.find("FAILED") != said.npos && said.find("FAILED") == said.rfind("FAILED"), "a part that is killed is not said once: %s", said.c_str());
  ok("a part that fails or is killed fails its test");
}

/* Launchers that say SPK_OK and have not done their work: two of them would agree. */
static void careless_launchers() {
  Runtime rt;
  Rng rng(3);
  const Experts e(W25, 1, rng);
  const Groups g(random_routes(rng, 2, 1, 1, 1, 1, false), 1, 2, 1);
  Call c(e, g, rng, false);
  c.args.experts.k = 256; /* 2 rows of 256 numbers, and out has room for 2 of 768 */
  const auto runs = [&](Launcher launch) { return [&, launch] { run(rt, launch, c, "it"); }; };
  passes("one that writes its rows", runs([](SpkRt*, const SpkExpertArgs* p) -> SpkStatus { return memset(p->out, 0, 1024), SPK_OK; }));
  stops(1, "one that does nothing", "it left 512 of its 512 numbers of out as they were", runs([](SpkRt*, const SpkExpertArgs*) -> SpkStatus { return SPK_OK; }));
  stops(1, "one that forgets a number", "it left 1 of its 512 numbers of out as they were, and wrote 0", runs([](SpkRt*, const SpkExpertArgs* p) -> SpkStatus { return memset(p->out, 0, 1022), SPK_OK; }));
  stops(1, "one that writes too many", "it left 0 of its 512 numbers of out as they were, and wrote 1", runs([](SpkRt*, const SpkExpertArgs* p) -> SpkStatus { return memset(p->out, 0, 1026), SPK_OK; }));
  stops(1, "one that leaves its queue", "it left byte 4 of the queues", runs([](SpkRt* r, const SpkExpertArgs*) -> SpkStatus { return ((uint8_t*)r->expert_next)[4] = 1, SPK_OK; }));
  ok("a launcher that writes too little of out, or too much, or leaves its queue as it is, is seen");
}

/* ‖a − b‖ / ‖b‖; not a number if one of a or b is none. */
static double distance(const float* a, const std::vector<float>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < b.size(); i++) d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), n += (double)b[i] * b[i];
  return sqrt(d / n);
}

/* main's step and prefill kernels against the definition (harness.cpp, reference): within rounding. */
static void near_the_definition(Format f, int rounding) {
  Runtime rt;
  Rng rng(3 + f + 10 * rounding);
  const Experts x(f, 10, rng, {0.1, false});
  const Groups g(random_routes(rng, 16, 5, x.n, 0, 5, true), x.n, 16, 5);
  emu::cfg.rounding = rounding;
  emu::cfg.seed = 5 + rounding;
  Call c(x, g, rng, false);
  std::vector<float> y, out;
  reference(x, g, c, y, out);
  double worst = 0;
  for (Launcher launch : {f == W25 ? main_k_w25_decode : main_k_mxfp4_moe, f == W25 ? main_k_w25_prefill : main_k_mxfp4_moe}) {
    c.scribble();
    run(rt, launch, c, "main");
    for (const double d : {distance(c.y.as<float>(), y), distance(values(c.out, out.size()).data(), out)}) {
      CHECK(d < 3e-3, "format %d, rounding %d: %g from the definition", (int)f, rounding, d); /* each on its own: max() would lose a NaN */
      worst = max(worst, d);
    }
  }
  ok("main's %s kernels, step and prefill, rounding %d: y and out are %.1e from the definition (out is BF16)", f == W25 ? "W25" : "MXFP4", rounding, worst);
}

/* A row alone (the line kernel) and among others (the batch kernel): the same bits, as on the device
 * (crates/sparkplug-cuda/tests/experts.rs). */
static void alone_and_in_a_batch(uint32_t rows, int rounding) {
  Runtime rt;
  Rng rng(9 + rows + 100 * rounding);
  const uint32_t top_k = 5;
  const Experts x(W25, 10, rng);
  const std::vector<Route> routes = random_routes(rng, rows, top_k, x.n, 0, top_k, true);
  const Groups g(routes, x.n, rows, top_k);
  emu::cfg.rounding = rounding;
  emu::cfg.seed = 40 + rounding;
  Call all(x, g, rng, true);
  run(rt, main_k_w25_decode, all, "the batch kernels");
  for (uint32_t t = 0; t < rows; t++) {
    std::vector<Route> mine;
    for (Route r : routes)
      if (r.token == t) r.token = 0, mine.push_back(r);
    const Groups one(mine, x.n, 1, top_k);
    Call c(x, one, rng, true);
    memcpy(c.a.as(), all.a.as() + t * kLat * 2, kLat * 2);
    run(rt, main_k_w25_decode, c, "the line kernels");
    CHECK(memcmp(c.out.as(), all.out.as() + t * kLat * 2, kLat * 2) == 0, "row %u of %u, rounding %d", t, rows, rounding);
    CHECK(memcmp(c.y.as(), all.y.as() + (size_t)t * top_k * kLat * 4, (size_t)top_k * kLat * 4) == 0, "row %u of %u, rounding %d", t, rows, rounding);
  }
  ok("%u rows of W25 in a batch have the bits each has alone, rounding %d", rows, rounding);
}

int main(int argc, char** argv) {
  options(argc, argv, {"--quick"}); /* it is quick as it is */
  who_is_who();
  prefill_instructions();
  broken_kernels();
  broken_accesses();
  broken_launches();
  parts_that_fail();
  careless_launchers();

  std::vector<std::function<void()>> parts;
  for (Format f : {W25, MXFP4})
    for (int rounding = 0; rounding < 3; rounding++) parts.push_back([=] { near_the_definition(f, rounding); });
  for (uint32_t rows : {5u, 16u})
    for (int rounding = 0; rounding < 3; rounding++) parts.push_back([=] { alone_and_in_a_batch(rows, rounding); });
  parallel(parts);
  return 0;
}

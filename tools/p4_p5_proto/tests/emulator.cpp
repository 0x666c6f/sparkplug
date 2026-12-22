/* emulator.cpp — whether the emulator is worth believing: what it must catch, and main's own kernels, which
 * must come out near the definition and agree with each other where the device's do. */
#include "harness.h"

#include <sys/wait.h>
#include <unistd.h>

/* Runs `body` in a process of its own; true if the emulator stopped it. */
static bool stopped(const std::function<void()>& body) {
  fflush(stdout);
  const pid_t child = fork();
  if (child == 0) {
    if (!freopen("/dev/null", "w", stderr)) _exit(1);
    body();
    _exit(0);
  }
  int status = 0;
  waitpid(child, &status, 0);
  return WIFEXITED(status) && WEXITSTATUS(status) == 70;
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

/* ‖a − b‖ / ‖b‖ */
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
    worst = max(worst, max(distance(c.y.as<float>(), y), distance(values(c.out, out.size()).data(), out)));
  }
  CHECK(worst < 3e-3, "format %d, rounding %d: %g from the definition", (int)f, rounding, worst);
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

int main() {
  CHECK(!stopped([] { emu::launch(dim3(2), dim3(64), 4, [] { (void)__shfl_xor_sync(~0u, 1u, 1u); }); }), "a sound kernel was stopped");
  CHECK(stopped([] {
          emu::launch(dim3(1), dim3(32), 4, [] {
            if (threadIdx.x != 5) (void)__shfl_xor_sync(~0u, 1u, 1u);
          });
        }),
        "a warp that diverged at a shuffle passed");
  CHECK(stopped([] {
          emu::launch(dim3(1), dim3(64), 4, [] {
            if (threadIdx.x != 5) __syncthreads();
          });
        }) == false,
        "a thread that has ended does not hold up a barrier, on the device either");
  CHECK(stopped([] {
          emu::launch(dim3(1), dim3(32), 128, [] { ((uint32_t*)emu::smem())[threadIdx.x + 1u] = 0u; });
        }),
        "a write past the shared memory of the launch passed");
  CHECK(stopped([] {
          static const uint32_t word = 0;
          emu::launch(dim3(1), dim3(32), 128, [] { emu::cp_async(4u * threadIdx.x, &word, 4, 4); });
        }),
        "a cp.async nobody waits for passed");
  uint32_t seen = 0;
  for (uint32_t seed = 1; seed <= 8; seed++) {
    CHECK(neighbours(seed, true) == 0, "a barrier did not hold");
    seen += neighbours(seed, false) != 0;
  }
  CHECK(seen == 8, "a missing barrier shows for %u of 8 seeds", seen);
  ok("a diverged warp, a write out of bounds, a forgotten cp.async and a missing barrier are all seen");

  std::vector<std::function<void()>> parts;
  for (Format f : {W25, MXFP4})
    for (int rounding = 0; rounding < 3; rounding++) parts.push_back([=] { near_the_definition(f, rounding); });
  for (uint32_t rows : {5u, 16u})
    for (int rounding = 0; rounding < 3; rounding++) parts.push_back([=] { alone_and_in_a_batch(rows, rounding); });
  parallel(parts);
  return 0;
}

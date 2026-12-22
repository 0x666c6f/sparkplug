#include "../../shim/rt.cpp"

extern "C" void fail_next_begin() { fail_begin = true; }
extern "C" void fail_next_end() { fail_end = true; }
extern "C" void fail_next_instantiate() { fail_instantiate = true; }
extern "C" void fail_next_wait() { fail_wait = true; }
extern "C" int capture_ends() { return ends; }
extern "C" int live_handles() { return handles; }
extern "C" bool clean_runtime(const SpkRt* rt) {
  return !capturing && !bad_sync && !last_error && (!rt || (!rt->capturing && !rt->lane && !rt->forked && !rt->room));
}
extern "C" bool on_side(const SpkRt* rt) { return rt->lane && rt->forked && rt->room; }

/* Inspect the runtime while it is still live, at the first sync during teardown. */
static thread_local const SpkRt* dropping;
extern "C" void watch_drop(const SpkRt* rt) { dropping = rt; }
int cudaStreamSynchronize(int) {
  if (capturing || (dropping && !clean_runtime(dropping))) ++bad_sync;
  dropping = nullptr;
  return 0;
}

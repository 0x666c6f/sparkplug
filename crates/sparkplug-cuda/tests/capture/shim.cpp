#include "memory.h"
#include "../../shim/rt.cpp"

extern "C" void fail_next_begin() { fail_begin = true; }
extern "C" void fail_next_end() { fail_end = true; }
extern "C" void fail_next_instantiate() { fail_instantiate = true; }
extern "C" void fail_next_record() { fail_record = true; }
extern "C" void fail_next_wait() { fail_wait = true; }
extern "C" void fail_next_graph() { fail_graph = true; }
extern "C" void fail_next_sync() { fail_sync = true; }
extern "C" void fail_malloc_in(int calls) { malloc_fails_in = calls; }
extern "C" void fail_next_memset() { fail_memset = true; }
extern "C" int device_faults() { return std::exchange(faults, 0); }
extern "C" void trace_kernels(SpkRt* rt) { rt->tracing = 1; }
/* The oldest of what the streams were given; false if there is none left. */
extern "C" bool next_op(StreamOp* out) {
  if (stream_ops.empty()) return false;
  *out = stream_ops.front();
  stream_ops.pop_front();
  return true;
}
extern "C" int capture_ends() { return ends; }
extern "C" int live_handles() { return handles; }
extern "C" int live_objects() { return made; }
extern "C" bool clean_runtime(const SpkRt* rt) {
  return !capturing && !bad_sync && !last_error && (!rt || (!rt->capturing && !rt->lane && !rt->forked && !rt->room));
}
extern "C" bool on_side(const SpkRt* rt) { return rt->lane && rt->forked && rt->room; }

/* Inspect the runtime while it is still live, at the first sync during teardown. */
static thread_local const SpkRt* dropping;
extern "C" void watch_drop(const SpkRt* rt) { dropping = rt; }
int cudaStreamSynchronize(int s) {
  if (capturing || (dropping && !clean_runtime(dropping))) ++bad_sync;
  dropping = nullptr;
  if (std::exchange(fail_sync, false)) return failed(cudaErrorInvalidValue);
  return give(OpSync, s);
}

/* The launchers launch on the lane's stream (spk_stream, common.cuh). What a kernel does is for the test to do. */
#define LAUNCHER(kernel, Args)                                 \
  extern "C" SpkStatus spk_k_##kernel(SpkRt* rt, const Args*) { \
    give(OpLaunch, rt->lane ? rt->side : rt->stream);          \
    return spk_launched(rt, #kernel);                          \
  }
LAUNCHER(embed_gather, SpkEmbedGatherArgs)
LAUNCHER(eagle3_tap, SpkResidNormArgs)
LAUNCHER(eagle3_fuse, SpkLinearArgs)
LAUNCHER(resid_norm, SpkResidNormArgs)
LAUNCHER(linear_decode, SpkLinearArgs)
LAUNCHER(linear_prefill, SpkLinearArgs)
LAUNCHER(router_topk, SpkRouterArgs)
LAUNCHER(w25_decode, SpkExpertArgs)
LAUNCHER(w25_prefill, SpkExpertArgs)
LAUNCHER(mxfp4_moe, SpkExpertArgs)
LAUNCHER(gdp_decode, SpkGdpDecodeArgs)
LAUNCHER(gdp_prefill, SpkGdpPrefillArgs)
LAUNCHER(dsa_index, SpkDsaIndexArgs)
LAUNCHER(smqa_attend, SpkSmqaArgs)
LAUNCHER(head_screen, SpkHeadArgs)
LAUNCHER(sample_verify, SpkSampleArgs)

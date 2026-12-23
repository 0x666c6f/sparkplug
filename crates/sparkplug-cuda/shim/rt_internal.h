/* rt_internal.h — what the runtime shim (rt.cpp) and the kernel launchers share.
 *
 * Not part of the C interface: nothing here crosses the language line. rt.cpp is the only file that
 * allocates, registers, copies or captures; the kernel files only launch, on the lane's stream.
 */
#ifndef SPARKPLUG_RT_INTERNAL_H
#define SPARKPLUG_RT_INTERNAL_H

#include <cuda_runtime.h>
#include <stdint.h>

#include "sparkplug_cuda.h"

#define SPK_LANE_EVENTS 8

struct SpkRt {
  cudaStream_t stream;
  /* Dual stream (ADR-013 §3, spk_rt_fork / spk_rt_lane / spk_rt_join): the side stream, which
   * joins a capture through the fork's wait, and the lane launches go to (0 the stream, 1 the
   * side; spk_stream in common.cuh). Fork and join events come from a pool, round robin: a wait
   * binds to its event's latest record, and every record is waited on at once. The side runs at
   * the greatest priority, so that its kernels take an SM before the origin's when both wait for
   * one (in a graph through each node's priority, cudaGraphInstantiateFlagUseNodePriority). */
  cudaStream_t side;
  int          side_prio; /* the side's launch priority: the device's greatest */
  int          lane;
  int          forked;    /* between spk_rt_fork and spk_rt_join */
  /* The start of a forked region: 1 until the stream's first matrix. In a batch that one (K03, spk_linear_batch)
   * leaves SMs to the side's short kernels and sets 2, for the kernel behind it not to take them only to wait there. */
  int          room;
  unsigned     ev_next;
  cudaEvent_t  ev[SPK_LANE_EVENTS];
  int          capturing;
  int          sm_count;
  SpkDeviceInfo info;
  /* 16 bytes of device memory for the streaming probe's result. Host-mapped (pinned) memory is
   * unsuitable: a device atomic on it costs ~0.4 µs on the GB10 (M0_NOTES.md §4). */
  unsigned long long* probe_out;
  /* K14's greedy pre-pass (k14_sample.cu): one pick of 8 bytes per slice of a row, at most
   * SPK_PICK_PARTS slices for each of SPK_PICK_ROWS rows. Device memory; only K14 launches on
   * rt->stream touch it, one after the other. */
  void*        pick_parts;
  /* K13's screen of the main head (k13_screen.cu): block maxima, counts and the rows a call
   * passes between its launches. Device memory, SPK_SCREEN_SCRATCH_BYTES. */
  void*        screen_scratch;
  /* K03 over the rows of several slots (k03_batch.cu): the sums over the column ranges between its
   * two launches, one buffer per lane. Device memory, SPK_LINEAR_PARTS_BYTES each. */
  void*        linear_parts[2];
  /* K06's work queues (k06_experts.cu, k_expert_line): the next item of a stage, per lane and stage,
   * SPK_EXPERT_NEXT_BYTES apart. A stage's launch leaves the other stage's at zero. Behind the four,
   * the state of K07's ring (k07_ring.cu), SPK_EXPERT_RING_BYTES, zero between launches: one for both
   * lanes, which never run two rings at once (these would share h as well). */
  void*        expert_next;
  char         err[512];
  /* SPARKPLUG_KERNEL_TRACE (rt.cpp): wall time per kernel name. */
  int          tracing, trace_n;
  /* Programmatic dependent launch (common.cuh, spk_launch); SPARKPLUG_NO_PDL=1 turns it off. */
  int          pdl;
  double       trace_last;
  /* Memory on demand (vmm.h): the driver's entry points and the reserved ranges, made by the first call that
   * asks for either. rt.cpp's alone. */
  struct SpkVmm* vmm;
  /* K04's FP8 path (k04_fp8.cu): the activations of a call as operands, between its two launches. The
   * caller's memory (spk_rt_linear_fp8); null without the path. */
  void*        fp8_q;
  uint64_t     fp8_bytes;
  struct {
    const char* name;
    unsigned long long launches;
    double seconds;
  } trace[64];
};

#define SPK_EXPERT_NEXT_BYTES 128
#define SPK_EXPERT_RING_BYTES 256
#define SPK_PICK_PARTS 64
#define SPK_PICK_ROWS 8
#define SPK_SCREEN_MAX_BLOCKS 1093 /* screen blocks of 60 tiles: heads up to 1,048,576 rows */
#define SPK_SCREEN_TMAX 4096       /* rows >= the collect bound one call keeps per activation row */
/* K13 per row: maxima, count, threshold and 64-bit candidate keys. */
#define SPK_SCREEN_SCRATCH_BYTES (SPK_STEP_ROWS * (4u * (SPK_SCREEN_MAX_BLOCKS + 2u) + 8u * SPK_SCREEN_TMAX))
#define SPK_LINEAR_PARTS_BYTES (4u * SPK_STEP_ROWS * 16u * 2304u) /* f32: the rows of 2,304 tiles × column ranges */

/* Records a formatted message in rt->err and returns `st` (rt may be NULL). */
SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) __attribute__((format(printf, 3, 4)));

/* After a kernel launch: turns a pending CUDA error into SPK_E_CUDA. */
SpkStatus spk_launched(SpkRt* rt, const char* what);

#define SPK_TRY(expr)                                 \
  do {                                                \
    SpkStatus spk_try_s_ = (expr);                    \
    if (spk_try_s_ != SPK_OK) return spk_try_s_;      \
  } while (0)

#define SPK_CUDA(rt, call)                                                                      \
  do {                                                                                          \
    cudaError_t spk_e_ = (call);                                                                \
    if (spk_e_ != cudaSuccess) return spk_fail((rt), SPK_E_CUDA, "%s: %s", #call, cudaGetErrorString(spk_e_)); \
  } while (0)

#define SPK_REQUIRE(rt, cond, ...)                                    \
  do {                                                                \
    if (!(cond)) return spk_fail((rt), SPK_E_INVALID, __VA_ARGS__);   \
  } while (0)

#endif /* SPARKPLUG_RT_INTERNAL_H */

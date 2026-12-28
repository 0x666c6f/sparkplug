/* sync_stream.h: Sparkplug's launchers on one synchronous CPU stream.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Define SPARKPLUG_EMU_SYNC_STREAM before including the adapter's cuda_emu.h, which includes this file.
 *
 *   - SPK_CUDA is that of common.cuh: it makes the call and returns SPK_E_CUDA for an error.
 *   - emu::sync_runtime makes this thread's one runtime. It has a stream, no side stream, and 16 guarded bytes at probe_out.
 *   - Every launch goes through cudaLaunchKernelEx. It and the asynchronous calls take that stream alone.
 *   - A call has its effect before it returns. The stream still counts as busy until cudaStreamSynchronize, and a
 *     blocking copy from a busy stream is refused: the runtime's stream is a non-blocking one, for which it does not wait.
 *   - What is not supported stops the process, because launchers may discard a result. */
#ifndef SPARKPLUG_EMU_SYNC_STREAM_H
#define SPARKPLUG_EMU_SYNC_STREAM_H

#ifdef CUDA_EMU_LAUNCH_EX_H
#error "launch_ex.h before the adapter: its launches would not check the stream"
#endif
#define cudaLaunchKernelEx emu_launch_on_any_stream
#include "emu/launch_ex.h"
#undef cudaLaunchKernelEx

using cudaError_t = int;
enum { cudaSuccess = 0, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
static inline const char* cudaGetErrorString(cudaError_t e) { return e ? "CUDA error" : "no error"; }

struct CUstream_st {
  static constexpr size_t kGuard = 128, kProbe = 16;
  alignas(128) uint8_t memory[kGuard + kProbe + kGuard];
  bool busy;
};

namespace emu {

inline thread_local cudaStream_t sync_stream = nullptr;

inline SpkRt* sync_runtime(int sms) {
  if (sync_stream) stop("a second synchronous runtime on this thread");
  sync_stream = new CUstream_st();
  memset(sync_stream->memory, 0xA5, sizeof sync_stream->memory);
  SpkRt* rt = runtime(sms);
  rt->stream = sync_stream;
  rt->probe_out = (unsigned long long*)(sync_stream->memory + CUstream_st::kGuard);
  return rt;
}

inline void on_host() {
  if (B.cur) stop("a runtime call from inside a kernel");
  B.idx = {0, 0, 0};
  if (!sync_stream) stop("a runtime call without a synchronous runtime");
}

inline void on_stream(cudaStream_t stream) {
  on_host();
  if (stream != sync_stream) stop("a stream that is not the runtime's");
}

inline bool overlap(uintptr_t a, size_t a_bytes, uintptr_t b, size_t b_bytes) { return a - b < b_bytes || b - a < a_bytes; }

/* A copy or fill that touches the probe stays inside its 16 bytes. Other ranges are the caller's to vouch for. */
inline void check_range(const void* p, size_t bytes) {
  if (!p || !bytes) stop("an empty copy or fill");
  const uintptr_t at = (uintptr_t)p, all = (uintptr_t)sync_stream->memory, probe = all + CUstream_st::kGuard;
  if (!overlap(at, bytes, all, sizeof sync_stream->memory)) return;
  if (at < probe || bytes > CUstream_st::kProbe || at - probe > CUstream_st::kProbe - bytes) stop("a copy or fill past the runtime's probe");
}

inline size_t pitched_bytes(size_t pitch, size_t width, size_t height) {
  size_t bytes;
  if (!width || !height || width > pitch || __builtin_mul_overflow(pitch, height - 1, &bytes) || __builtin_add_overflow(bytes, width, &bytes))
    stop("a pitched copy of no valid shape");
  return bytes;
}

}  // namespace emu

/* static: another object may have launch_ex.h's own function of this name and type, and the linker would keep one of the two. */
template <class... K, class... A>
static inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(K...), A&&... args) {
  if (config) { /* launch_ex.h refuses a null one */
    const auto& [grid, block, smem, stream, attrs, count] = *config;
    emu::on_stream(stream);
    if (count) emu::stop("a launch attribute on the synchronous stream");
    stream->busy = true;
  }
  return emu_launch_on_any_stream(config, kernel, std::forward<A>(args)...);
}

static inline cudaError_t cudaMemsetAsync(void* dst, int value, size_t bytes, cudaStream_t stream) {
  emu::on_stream(stream);
  emu::check_range(dst, bytes);
  memset(dst, value, bytes);
  stream->busy = true;
  return cudaSuccess;
}

static inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t height,
                                            int kind, cudaStream_t stream) {
  emu::on_stream(stream);
  if (kind != cudaMemcpyDeviceToDevice) emu::stop("a pitched copy that is not device to device");
  const size_t to = emu::pitched_bytes(dst_pitch, width, height), from = emu::pitched_bytes(src_pitch, width, height);
  emu::check_range(dst, to);
  emu::check_range(src, from);
  if (emu::overlap((uintptr_t)dst, to, (uintptr_t)src, from)) emu::stop("a pitched copy onto its source");
  for (size_t r = 0; r < height; r++) memcpy((uint8_t*)dst + r * dst_pitch, (const uint8_t*)src + r * src_pitch, width);
  stream->busy = true;
  return cudaSuccess;
}

static inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  emu::on_stream(stream);
  for (size_t i = 0; i < sizeof stream->memory; i++)
    if (i - CUstream_st::kGuard >= CUstream_st::kProbe && stream->memory[i] != 0xA5) emu::stop("a kernel wrote past the runtime's probe");
  stream->busy = false;
  return cudaSuccess;
}

static inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
  emu::on_host();
  if (kind != cudaMemcpyDeviceToHost) emu::stop("a blocking copy that is not device to host");
  if (emu::sync_stream->busy) emu::stop("a blocking copy before the stream was synchronized");
  emu::check_range(dst, bytes);
  emu::check_range(src, bytes);
  if (emu::overlap((uintptr_t)dst, bytes, (uintptr_t)src, bytes)) emu::stop("a copy onto its source");
  memcpy(dst, src, bytes);
  return cudaSuccess;
}

#endif /* SPARKPLUG_EMU_SYNC_STREAM_H */

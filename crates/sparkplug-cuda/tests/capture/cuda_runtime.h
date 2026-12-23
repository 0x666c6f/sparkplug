/* Host-only CUDA calls for testing rt.cpp. Each test owns one runtime on its thread. */
#pragma once
#include <cstdlib>
#include <cstring>
#include <deque>
#include <utility>

using cudaStream_t = int;
using cudaEvent_t = int;
using cudaGraph_t = int*;
using cudaGraphExec_t = int*;
using cudaError_t = int;
enum { cudaSuccess, cudaErrorInvalidValue, cudaErrorMemoryAllocation, cudaErrorNotSupported,
       cudaStreamCaptureModeThreadLocal, cudaGraphInstantiateFlagUseNodePriority, cudaDeviceMapHost,
       cudaDeviceScheduleSpin, cudaDeviceScheduleYield, cudaStreamNonBlocking, cudaEventDisableTiming,
       cudaHostRegisterMapped, cudaHostRegisterDefault, cudaHostRegisterReadOnly, cudaHostAllocMapped,
       cudaMemcpyDefault, cudaMemLocationTypeDevice, cudaMemAdviseSetReadMostly };
enum cudaDeviceAttr { cudaDevAttrIntegrated, cudaDevAttrCanMapHostMemory, cudaDevAttrUnifiedAddressing,
                      cudaDevAttrHostRegisterSupported, cudaDevAttrHostRegisterReadOnlySupported,
                      cudaDevAttrCanUseHostPointerForRegisteredMem, cudaDevAttrPageableMemoryAccess,
                      cudaDevAttrPageableMemoryAccessUsesHostPageTables, cudaDevAttrConcurrentManagedAccess,
                      cudaDevAttrDirectManagedMemAccessFromHost };
struct cudaDeviceProp {
  int major, minor, multiProcessorCount, totalGlobalMem, regsPerMultiprocessor, sharedMemPerMultiprocessor,
      sharedMemPerBlockOptin, maxThreadsPerMultiProcessor, l2CacheSize;
  char name[256];
};
struct cudaMemLocation { int type, id; };

/* What the streams are given, in issue order (lanes.rs). `at` is the event of a record or a wait, the graph that is
 * launched, or the one a capture ended with, 0 if it failed. */
enum { OpLaunch, OpRecord, OpWait, OpCopy, OpSync, OpBegin, OpEnd, OpGraph };
struct StreamOp { int kind, stream, at; };
inline thread_local std::deque<StreamOp> stream_ops;
inline int give(int kind, int stream, int at = 0) { stream_ops.push_back({kind, stream, at}); return 0; }

/* A call that fails returns its error and leaves it pending, as CUDA's do. `handles`: graphs and their executables.
 * `made`: streams, events and memory that are not given back. */
inline thread_local bool capturing, fail_begin, fail_end, fail_instantiate, fail_record, fail_wait, fail_graph, fail_sync;
inline thread_local int handles, graphs, ends, bad_sync, last_error, made;
inline thread_local int malloc_fails_in; /* so many calls of cudaMalloc from now; 0: none does */
inline int cudaGetLastError() { return std::exchange(last_error, 0); }
inline int failed(int e) { return last_error = e; }

inline int cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline int cudaGetDeviceProperties(cudaDeviceProp* p, int) { *p = {}; p->multiProcessorCount = 48; return 0; }
inline int cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline int cudaSetDeviceFlags(int) { return 0; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaDeviceGetStreamPriorityRange(int*, int*) { return 0; }
inline int cudaStreamCreateWithFlags(int* s, int) { *s = 1; ++made; return 0; }
inline int cudaStreamCreateWithPriority(int* s, int, int) { *s = 2; ++made; return 0; }
inline int cudaStreamDestroy(int) { --made; return 0; }
inline int cudaEventCreateWithFlags(int* e, int) { static thread_local int events; *e = ++events; ++made; return 0; }
inline int cudaEventDestroy(int) { --made; return 0; }
inline int cudaMalloc(void** p, size_t n) {
  *p = malloc_fails_in && --malloc_fails_in == 0 ? nullptr : malloc(n);
  if (!*p) return failed(cudaErrorMemoryAllocation);
  ++made;
  return 0;
}
inline int cudaFree(void* p) {
  if (p) --made;
  free(p);
  return 0;
}
/* Memory on demand (cuda.h): a write to an address that has none is what a device faults on. */
namespace driver { inline bool writable(const void*, size_t); }
inline thread_local int faults;
inline thread_local bool fail_memset;
inline int cudaMemsetAsync(void* p, int value, size_t n, int) {
  if (std::exchange(fail_memset, false)) return failed(cudaErrorInvalidValue);
  if (!driver::writable(p, n)) return ++faults, failed(cudaErrorInvalidValue);
#ifndef SPK_STUB_NO_MEMSET /* tests/launchers: what a launcher is handed there is an address and no memory */
  memset(p, value, n);
#endif
  return 0;
}
inline int cudaHostRegister(...) { return failed(cudaErrorNotSupported); }
inline int cudaHostUnregister(...) { return failed(cudaErrorNotSupported); }
inline int cudaHostAlloc(...) { return failed(cudaErrorNotSupported); }
inline int cudaFreeHost(...) { return failed(cudaErrorNotSupported); }
inline int cudaHostGetDevicePointer(...) { return failed(cudaErrorNotSupported); }
inline int cudaMemAdvise(...) { return failed(cudaErrorNotSupported); }
inline int cudaMemcpyAsync(void* to, const void* from, size_t n, int, int s) {
  if (!driver::writable(to, n)) return ++faults, failed(cudaErrorInvalidValue);
  memmove(to, from, n);
  return give(OpCopy, s);
}
inline const char* cudaGetErrorString(int) { return "injected error"; }

inline int cudaEventRecord(int e, int s) {
  if (std::exchange(fail_record, false)) return failed(cudaErrorInvalidValue);
  return give(OpRecord, s, e);
}
inline int cudaStreamWaitEvent(int s, int e, int) {
  if (std::exchange(fail_wait, false)) return failed(cudaErrorInvalidValue);
  return give(OpWait, s, e);
}
int cudaStreamSynchronize(int);
inline int cudaStreamBeginCapture(int s, int) {
  if (capturing || std::exchange(fail_begin, false)) return failed(cudaErrorInvalidValue);
  capturing = true;
  return give(OpBegin, s);
}
/* A graph and its executable are the graph's number. */
inline int cudaStreamEndCapture(int s, cudaGraph_t* g) {
  ++ends;
  const bool ended = std::exchange(capturing, false) && !std::exchange(fail_end, false);
  give(OpEnd, s, ended ? ++graphs : 0);
  if (!ended) return failed(cudaErrorInvalidValue);
  *g = new int(graphs);
  ++handles;
  return 0;
}
inline int cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t g, int) {
  if (std::exchange(fail_instantiate, false)) return failed(cudaErrorInvalidValue);
  *x = new int(*g);
  ++handles;
  return 0;
}
inline int cudaGraphLaunch(cudaGraphExec_t x, int s) {
  if (std::exchange(fail_graph, false)) return failed(cudaErrorInvalidValue);
  return give(OpGraph, s, *x);
}
inline int cudaGraphDestroy(cudaGraph_t g) { delete g; --handles; return 0; }
inline int cudaGraphExecDestroy(cudaGraphExec_t x) { delete x; --handles; return 0; }

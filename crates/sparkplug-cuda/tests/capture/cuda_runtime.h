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

inline int cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline int cudaGetDeviceProperties(cudaDeviceProp* p, int) { *p = {}; return 0; }
inline int cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline int cudaSetDeviceFlags(int) { return 0; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaDeviceGetStreamPriorityRange(int*, int*) { return 0; }
inline int cudaStreamCreateWithFlags(int* s, int) { *s = 1; return 0; }
inline int cudaStreamCreateWithPriority(int* s, int, int) { *s = 2; return 0; }
inline int cudaStreamDestroy(int) { return 0; }
inline int cudaEventCreateWithFlags(int* e, int) { static thread_local int events; *e = ++events; return 0; }
inline int cudaEventDestroy(int) { return 0; }
inline int cudaMalloc(void** p, size_t n) { *p = malloc(n); return *p ? 0 : cudaErrorMemoryAllocation; }
inline int cudaFree(void* p) { free(p); return 0; }
inline int cudaMemsetAsync(void*, int, size_t, int) { return 0; }
inline int cudaHostRegister(...) { return cudaErrorNotSupported; }
inline int cudaHostUnregister(...) { return cudaErrorNotSupported; }
inline int cudaHostAlloc(...) { return cudaErrorNotSupported; }
inline int cudaFreeHost(...) { return cudaErrorNotSupported; }
inline int cudaHostGetDevicePointer(...) { return cudaErrorNotSupported; }
inline int cudaMemAdvise(...) { return cudaErrorNotSupported; }
inline int cudaMemcpyAsync(void* to, const void* from, size_t n, int, int s) { memmove(to, from, n); return give(OpCopy, s); }
inline const char* cudaGetErrorString(int) { return "injected error"; }

inline thread_local bool capturing, fail_begin, fail_end, fail_instantiate, fail_record, fail_wait;
inline thread_local int handles, graphs, ends, bad_sync, last_error;
inline int cudaGetLastError() { return std::exchange(last_error, 0); }
inline int cudaEventRecord(int e, int s) {
  if (std::exchange(fail_record, false)) return last_error = cudaErrorInvalidValue;
  return give(OpRecord, s, e);
}
inline int cudaStreamWaitEvent(int s, int e, int) {
  if (std::exchange(fail_wait, false)) return last_error = cudaErrorInvalidValue;
  return give(OpWait, s, e);
}
int cudaStreamSynchronize(int);
inline int cudaStreamBeginCapture(int s, int) {
  if (capturing || std::exchange(fail_begin, false)) return last_error = cudaErrorInvalidValue;
  capturing = true;
  return give(OpBegin, s);
}
/* A graph and its executable are the graph's number. */
inline int cudaStreamEndCapture(int s, cudaGraph_t* g) {
  ++ends;
  const bool ended = std::exchange(capturing, false) && !std::exchange(fail_end, false);
  give(OpEnd, s, ended ? ++graphs : 0);
  if (!ended) return last_error = cudaErrorInvalidValue;
  *g = new int(graphs);
  ++handles;
  return 0;
}
inline int cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t g, int) {
  if (std::exchange(fail_instantiate, false)) return last_error = cudaErrorInvalidValue;
  *x = new int(*g);
  ++handles;
  return 0;
}
inline int cudaGraphLaunch(cudaGraphExec_t x, int s) { return give(OpGraph, s, *x); }
inline int cudaGraphDestroy(cudaGraph_t g) { delete g; --handles; return 0; }
inline int cudaGraphExecDestroy(cudaGraphExec_t x) { delete x; --handles; return 0; }

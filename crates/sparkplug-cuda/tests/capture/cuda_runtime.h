/* Host-only CUDA calls for testing rt.cpp. Each test owns one runtime on its thread. */
#pragma once
#include <cstdlib>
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

inline int cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline int cudaGetDeviceProperties(cudaDeviceProp* p, int) { *p = {}; return 0; }
inline int cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline int cudaSetDeviceFlags(int) { return 0; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaDeviceGetStreamPriorityRange(int*, int*) { return 0; }
inline int cudaStreamCreateWithFlags(int* s, int) { *s = 1; return 0; }
inline int cudaStreamCreateWithPriority(int* s, int, int) { *s = 2; return 0; }
inline int cudaStreamDestroy(int) { return 0; }
inline int cudaEventCreateWithFlags(int*, int) { return 0; }
inline int cudaEventDestroy(int) { return 0; }
inline int cudaEventRecord(int, int) { return 0; }
inline int cudaMalloc(void** p, size_t n) { *p = malloc(n); return *p ? 0 : cudaErrorMemoryAllocation; }
inline int cudaFree(void* p) { free(p); return 0; }
inline int cudaMemsetAsync(void*, int, size_t, int) { return 0; }
inline int cudaHostRegister(...) { return cudaErrorNotSupported; }
inline int cudaHostUnregister(...) { return cudaErrorNotSupported; }
inline int cudaHostAlloc(...) { return cudaErrorNotSupported; }
inline int cudaFreeHost(...) { return cudaErrorNotSupported; }
inline int cudaHostGetDevicePointer(...) { return cudaErrorNotSupported; }
inline int cudaMemAdvise(...) { return cudaErrorNotSupported; }
inline int cudaMemcpyAsync(...) { return cudaErrorNotSupported; }
inline const char* cudaGetErrorString(int) { return "injected error"; }

inline thread_local bool capturing, fail_begin, fail_end, fail_instantiate, fail_wait;
inline thread_local int handles, ends, bad_sync, last_error;
inline int cudaGetLastError() { return std::exchange(last_error, 0); }
inline int cudaStreamWaitEvent(int, int, int) {
  if (std::exchange(fail_wait, false)) return last_error = cudaErrorInvalidValue;
  return 0;
}
int cudaStreamSynchronize(int);
inline int cudaStreamBeginCapture(int, int) {
  if (capturing || std::exchange(fail_begin, false)) return last_error = cudaErrorInvalidValue;
  capturing = true;
  return 0;
}
inline int cudaStreamEndCapture(int, cudaGraph_t* g) {
  ++ends;
  if (!std::exchange(capturing, false) || std::exchange(fail_end, false)) return last_error = cudaErrorInvalidValue;
  *g = &handles;
  ++handles;
  return 0;
}
inline int cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t, int) {
  if (std::exchange(fail_instantiate, false)) return last_error = cudaErrorInvalidValue;
  *x = &handles;
  ++handles;
  return 0;
}
inline int cudaGraphLaunch(cudaGraphExec_t, int) { return 0; }
inline int cudaGraphDestroy(cudaGraph_t) { --handles; return 0; }
inline int cudaGraphExecDestroy(cudaGraphExec_t) { --handles; return 0; }

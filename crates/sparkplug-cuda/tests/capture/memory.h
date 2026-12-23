/* CUDA's memory for the tests that count it (memory.rs), from count_memory() on and on that thread. For all others the
 * calls of cuda_runtime.h stay as they are: those know neither pinned memory nor registrations. Included in front of
 * rt.cpp, so that its calls are these. */
#pragma once
#include <cuda_runtime.h>
#include <map>

namespace memory {
enum Kind { Device, Pinned, Registered, Kinds };
/* Calls that made something of a kind and that took it back. `wrong` ones are refused, as CUDA does: the address is not
 * held, or as another kind. One that comes while a stream still has work is wrong too. */
struct Calls { int made[Kinds], gone[Kinds], wrong; };
inline thread_local Calls calls;
inline thread_local std::map<void*, Kind> held;
inline thread_local bool counted, full, stuck; /* full, stuck: the next allocation, the next free fails */

/* The host has waited for all that the two streams (1 and 2) were given. */
inline bool idle() {
  int waited = 0;
  for (auto op = stream_ops.rbegin(); op != stream_ops.rend() && waited != 3; ++op) {
    if (op->kind == OpSync) waited |= op->stream;
    else if (!(waited & op->stream)) return false;
  }
  return true;
}
inline int make(Kind kind, void* p) {
  held[p] = kind;
  ++calls.made[kind];
  return 0;
}
inline int take_back(Kind kind, void* p) {
  if (std::exchange(stuck, false)) return last_error = cudaErrorInvalidValue;
  const auto at = held.find(p);
  const bool known = at != held.end() && at->second == kind;
  if (!known || !idle()) ++calls.wrong;
  if (!known) return last_error = cudaErrorInvalidValue;
  held.erase(at);
  ++calls.gone[kind];
  return 0;
}

inline int alloc(void** p, size_t n) {
  if (std::exchange(full, false)) return last_error = cudaErrorMemoryAllocation;
  const int e = cudaMalloc(p, n);
  return e || !counted ? e : make(Device, *p);
}
inline int release(void* p) {
  const int e = counted && p ? take_back(Device, p) : 0;
  return e ? e : cudaFree(p);
}
inline int alloc_host(void** p, size_t n, int flags) {
  if (!counted) return cudaHostAlloc(p, n, flags);
  if (std::exchange(full, false)) return last_error = cudaErrorMemoryAllocation;
  return make(Pinned, *p = malloc(n));
}
inline int free_host(void* p) {
  if (!counted) return cudaFreeHost(p);
  const int e = take_back(Pinned, p);
  if (!e) free(p);
  return e;
}
inline int enlist(void* p, size_t n, unsigned flags) { return counted ? make(Registered, p) : cudaHostRegister(p, n, flags); }
inline int discharge(void* p) { return counted ? take_back(Registered, p) : cudaHostUnregister(p); }
inline int device_pointer(void** d, void* p, int flags) {
  if (!held.count(p)) return cudaHostGetDevicePointer(d, p, flags);
  *d = p;
  return 0;
}
/* The device can do all that is asked about: register host memory, also read-only. */
inline int attribute(int* v, cudaDeviceAttr a, int device) {
  if (!counted) return cudaDeviceGetAttribute(v, a, device);
  *v = 1;
  return 0;
}
}  // namespace memory

extern "C" void count_memory() { memory::counted = true; }
extern "C" void run_out_of_memory() { memory::full = true; }
extern "C" void fail_next_free() { memory::stuck = true; }
/* The calls since this was last asked. */
extern "C" memory::Calls memory_calls() { return std::exchange(memory::calls, {}); }

#define cudaMalloc memory::alloc
#define cudaFree memory::release
#define cudaHostAlloc memory::alloc_host
#define cudaFreeHost memory::free_host
#define cudaHostRegister memory::enlist
#define cudaHostUnregister memory::discharge
#define cudaHostGetDevicePointer memory::device_pointer
#define cudaDeviceGetAttribute memory::attribute

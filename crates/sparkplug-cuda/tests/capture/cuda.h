/* The driver's memory calls for testing vmm.h on the host, and a device made of host memory behind them (vmm.rs).
 * State is the thread's, as in cuda_runtime.h: each test owns one runtime.
 *
 * The cu* functions are declared as <cuda.h> declares them and defined nowhere. vmm.h takes their types; a call of
 * one would not link, here as little as against a library that has no libcuda in it. What answers is the driver
 * below, by the names cudaGetDriverEntryPointByVersion is asked for. */
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>

using CUresult = int;
enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2 };
using CUdevice = int;
using CUcontext = struct CUctx_st*;
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;
enum CUdevice_attribute { CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102 };
enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemAllocationHandleType { CU_MEM_HANDLE_TYPE_NONE = 0 };
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum CUmemAccess_flags { CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };
enum CUmemAllocationGranularity_flags { CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0 };
struct CUmemLocation { CUmemLocationType type; int id; };
struct CUmemAllocationProp {
  CUmemAllocationType type;
  CUmemAllocationHandleType requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct { unsigned char compressionType, gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
};
struct CUmemAccessDesc { CUmemLocation location; CUmemAccess_flags flags; };

/* As the header renames it. The driver knows it by the name of the API all the same (cudaGetDriverEntryPointByVersion
 * below), as a GB10's does. */
#define cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease_v2
CUresult cuDeviceGet(CUdevice*, int);
CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);
CUresult cuDevicePrimaryCtxRetain(CUcontext*, CUdevice);
CUresult cuDevicePrimaryCtxRelease(CUdevice);
CUresult cuCtxSetCurrent(CUcontext);
CUresult cuMemGetAllocationGranularity(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
CUresult cuMemAddressReserve(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
CUresult cuMemAddressFree(CUdeviceptr, size_t);
CUresult cuMemCreate(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
CUresult cuMemRelease(CUmemGenericAllocationHandle);
CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
CUresult cuMemUnmap(CUdeviceptr, size_t);
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

namespace driver {
/* What this device maps memory in. vmm.h makes its chunks of it: 2 MiB, 32 of these. */
constexpr size_t granule = 64 * 1024;
/* Every byte of an address without memory, and of memory that was just mapped: neither is zero, so that zeros
 * are somebody's work. A real device faults on the first and promises nothing about the second. */
constexpr unsigned char unmapped_byte = 0xDB, fresh_byte = 0xA5;

struct Mapping { CUmemGenericAllocationHandle handle; size_t size; bool accessible; };
struct Range { size_t size; std::map<size_t, Mapping> mappings; };
/* Calls that did what they were asked since the last look. `wrong`: calls a driver refuses or that no caller
 * should make, such as a range freed with memory in it, a handle released while mapped, memory mapped over
 * memory, or anything that is not on the granule. */
struct Calls { int reserved, freed, created, released, mapped, unmapped, accessible, wrong; };
/* What is held now. */
struct Live { uint64_t ranges, handles, mappings, bytes, contexts; };
enum Call { Reserve, Create, Map, Access, Unmap, Release, Free, Calls_ };

inline thread_local std::map<CUdeviceptr, Range> ranges;
inline thread_local std::map<CUmemGenericAllocationHandle, std::pair<size_t, bool>> handles; /* size, mapped */
inline thread_local Calls calls;
inline thread_local uint64_t budget = UINT64_MAX, in_use, next_handle, contexts;
inline thread_local bool absent;        /* the device does not map memory on demand */
inline thread_local bool no_release;   /* the driver has no entry point that gives a context back */
inline thread_local int hidden_in;      /* so many entry points from now; the last of them the driver does not have */
inline thread_local int fails_in[Calls_]; /* so many calls of a kind from now; the last of them fails */
inline thread_local unsigned version_asked;

inline bool fails(Call c) { return fails_in[c] && --fails_in[c] == 0; }
inline CUresult wrong() { ++calls.wrong; return CUDA_ERROR_INVALID_VALUE; }
inline unsigned char* bytes_at(CUdeviceptr p) { return reinterpret_cast<unsigned char*>(static_cast<uintptr_t>(p)); }
/* The reserved range an address lies in. */
inline std::map<CUdeviceptr, Range>::iterator range_of(CUdeviceptr p, size_t size) {
  auto at = ranges.upper_bound(p);
  if (at == ranges.begin()) return ranges.end();
  --at;
  return p - at->first + size <= at->second.size ? at : ranges.end();
}

inline CUresult device_get(CUdevice* d, int ordinal) { *d = ordinal; return CUDA_SUCCESS; }
inline CUresult device_attribute(int* v, CUdevice_attribute a, CUdevice) {
  *v = a == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED && !absent;
  return CUDA_SUCCESS;
}
inline CUresult context_retain(CUcontext* c, CUdevice) {
  ++contexts;
  ++made;
  *c = reinterpret_cast<CUcontext>(&contexts);
  return CUDA_SUCCESS;
}
inline CUresult context_release(CUdevice) {
  if (!contexts) return wrong();
  --contexts;
  --made;
  return CUDA_SUCCESS;
}
inline CUresult context_set_current(CUcontext c) { return c == reinterpret_cast<CUcontext>(&contexts) ? CUDA_SUCCESS : wrong(); }
inline CUresult granularity(size_t* g, const CUmemAllocationProp* p, CUmemAllocationGranularity_flags) {
  if (p->type != CU_MEM_ALLOCATION_TYPE_PINNED || p->location.type != CU_MEM_LOCATION_TYPE_DEVICE) return wrong();
  *g = granule;
  return CUDA_SUCCESS;
}
inline CUresult address_reserve(CUdeviceptr* p, size_t size, size_t alignment, CUdeviceptr, unsigned long long) {
  if (!size || size % granule || !alignment || alignment % granule) return wrong();
  if (fails(Reserve)) return CUDA_ERROR_OUT_OF_MEMORY;
  void* m = aligned_alloc(alignment, size);
  if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
  memset(m, unmapped_byte, size);
  *p = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(m));
  ranges[*p] = Range{size, {}};
  ++made;
  ++calls.reserved;
  return CUDA_SUCCESS;
}
inline CUresult address_free(CUdeviceptr p, size_t size) {
  const auto at = ranges.find(p);
  if (at == ranges.end() || at->second.size != size || !at->second.mappings.empty()) return wrong();
  if (fails(Free)) return CUDA_ERROR_INVALID_VALUE;
  ranges.erase(at);
  free(bytes_at(p));
  --made;
  ++calls.freed;
  return CUDA_SUCCESS;
}
inline CUresult create(CUmemGenericAllocationHandle* h, size_t size, const CUmemAllocationProp* p, unsigned long long) {
  if (!size || size % granule || p->type != CU_MEM_ALLOCATION_TYPE_PINNED) return wrong();
  if (fails(Create) || size > budget - in_use) return CUDA_ERROR_OUT_OF_MEMORY;
  *h = ++next_handle;
  handles[*h] = {size, false};
  in_use += size;
  ++made;
  ++calls.created;
  return CUDA_SUCCESS;
}
inline CUresult release(CUmemGenericAllocationHandle h) {
  const auto at = handles.find(h);
  if (at == handles.end() || at->second.second) return wrong();
  if (fails(Release)) return CUDA_ERROR_INVALID_VALUE;
  in_use -= at->second.first;
  handles.erase(at);
  --made;
  ++calls.released;
  return CUDA_SUCCESS;
}
inline CUresult map(CUdeviceptr p, size_t size, size_t offset, CUmemGenericAllocationHandle h, unsigned long long) {
  const auto range = range_of(p, size);
  const auto handle = handles.find(h);
  if (range == ranges.end() || handle == handles.end() || handle->second.second || handle->second.first != size || offset) return wrong();
  const size_t at = p - range->first;
  if (at % granule) return wrong();
  for (const auto& m : range->second.mappings) {
    if (m.first < at + size && at < m.first + m.second.size) return wrong();
  }
  if (fails(Map)) return CUDA_ERROR_INVALID_VALUE;
  range->second.mappings[at] = Mapping{h, size, false};
  handle->second.second = true;
  memset(bytes_at(p), fresh_byte, size);
  ++calls.mapped;
  return CUDA_SUCCESS;
}
inline CUresult unmap(CUdeviceptr p, size_t size) {
  const auto range = range_of(p, size);
  if (range == ranges.end()) return wrong();
  const auto m = range->second.mappings.find(p - range->first);
  if (m == range->second.mappings.end() || m->second.size != size) return wrong();
  if (fails(Unmap)) return CUDA_ERROR_INVALID_VALUE;
  handles[m->second.handle].second = false;
  range->second.mappings.erase(m);
  memset(bytes_at(p), unmapped_byte, size);
  ++calls.unmapped;
  return CUDA_SUCCESS;
}
inline CUresult set_access(CUdeviceptr p, size_t size, const CUmemAccessDesc* d, size_t count) {
  const auto range = range_of(p, size);
  if (range == ranges.end() || count != 1 || d->flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE) return wrong();
  const auto m = range->second.mappings.find(p - range->first);
  if (m == range->second.mappings.end() || m->second.size != size) return wrong();
  if (fails(Access)) return CUDA_ERROR_INVALID_VALUE;
  m->second.accessible = true;
  ++calls.accessible;
  return CUDA_SUCCESS;
}

/* Whether a write of `n` bytes at `p` lands in memory that is mapped and may be written, or outside every
 * reserved range: what the device would not fault on. */
inline bool writable(const void* p, size_t n) {
  const CUdeviceptr a = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  auto range = ranges.upper_bound(a);
  if (range == ranges.begin()) return true;
  --range;
  if (a >= range->first + range->second.size) return true;
  size_t at = a - range->first;
  const size_t end = at + n;
  for (const auto& m : range->second.mappings) {
    if (m.first > at) break;
    if (m.second.accessible && at < m.first + m.second.size) at = m.first + m.second.size;
  }
  return at >= end;
}
}  // namespace driver

enum cudaDriverEntryPointQueryResult { cudaDriverEntryPointSuccess, cudaDriverEntryPointSymbolNotFound, cudaDriverEntryPointVersionNotSufficent };
enum { cudaEnableDefault = 0 };
inline int cudaGetDevice(int* ordinal) { *ordinal = 0; return 0; }
inline int cudaGetDriverEntryPointByVersion(const char* name, void** fn, unsigned version, unsigned long long flags, cudaDriverEntryPointQueryResult* found) {
  static const struct { const char* name; void* fn; } entries[] = {
      {"cuDeviceGet", reinterpret_cast<void*>(&driver::device_get)},
      {"cuDeviceGetAttribute", reinterpret_cast<void*>(&driver::device_attribute)},
      {"cuDevicePrimaryCtxRetain", reinterpret_cast<void*>(&driver::context_retain)},
      {"cuDevicePrimaryCtxRelease", reinterpret_cast<void*>(&driver::context_release)},
      {"cuCtxSetCurrent", reinterpret_cast<void*>(&driver::context_set_current)},
      {"cuMemGetAllocationGranularity", reinterpret_cast<void*>(&driver::granularity)},
      {"cuMemAddressReserve", reinterpret_cast<void*>(&driver::address_reserve)},
      {"cuMemAddressFree", reinterpret_cast<void*>(&driver::address_free)},
      {"cuMemCreate", reinterpret_cast<void*>(&driver::create)},
      {"cuMemRelease", reinterpret_cast<void*>(&driver::release)},
      {"cuMemMap", reinterpret_cast<void*>(&driver::map)},
      {"cuMemUnmap", reinterpret_cast<void*>(&driver::unmap)},
      {"cuMemSetAccess", reinterpret_cast<void*>(&driver::set_access)},
  };
  driver::version_asked = version;
  *fn = nullptr;
  *found = cudaDriverEntryPointSymbolNotFound;
  if (flags != cudaEnableDefault) return failed(cudaErrorInvalidValue);
  if (driver::hidden_in && --driver::hidden_in == 0) return 0;
  if (driver::no_release && !strncmp(name, "cuDevicePrimaryCtxRelease", 25)) return 0;
  for (const auto& e : entries) {
    if (strcmp(e.name, name)) continue;
    *fn = e.fn;
    *found = cudaDriverEntryPointSuccess;
    return 0;
  }
  ++driver::calls.wrong;
  return 0;
}

extern "C" void vmm_absent() { driver::absent = true; }
extern "C" void vmm_hide_entry_in(int lookups) { driver::hidden_in = lookups; }
extern "C" void vmm_no_release() { driver::no_release = true; }
extern "C" void vmm_budget(uint64_t bytes) { driver::budget = bytes; }
extern "C" void vmm_fail_in(int call, int calls) { driver::fails_in[call] = calls; }
extern "C" unsigned vmm_version_asked() { return driver::version_asked; }
/* The calls since this was last asked. */
extern "C" driver::Calls vmm_calls() { return std::exchange(driver::calls, {}); }
extern "C" driver::Live vmm_live() {
  driver::Live live{driver::ranges.size(), driver::handles.size(), 0, driver::in_use, driver::contexts};
  for (const auto& r : driver::ranges) live.mappings += r.second.mappings.size();
  return live;
}

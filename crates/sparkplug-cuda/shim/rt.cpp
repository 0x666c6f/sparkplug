/* rt.cpp — the runtime shim: the only file that touches the CUDA runtime's memory, registration,
 * copy and graph-capture API (ARCHITECTURE.md §5.2). Kernel files only launch, on the lane's stream.
 *
 * Memory classes on the GB10 (unified memory; measured in the M0 residency spike, M0_NOTES.md §4):
 *   STATE, SCRATCH, CONTROL → cudaMalloc. Device memory streams ~35 % faster than HMM-mirrored host
 *                      pages and allocates at tens of ms per GiB. The host reaches it with
 *                      spk_rt_copy (≈ 4 µs for a control block). CONTROL is device memory too:
 *                      a kernel that touches host-mapped memory pays ~2–3 µs, a device atomic on
 *                      it ~0.4 µs, and a decode step launches several hundred kernels.
 *   STAGING          → cudaHostAlloc(Mapped): one address valid on both sides, for bulk host
 *                      transfers (weight copies, token readback).
 */
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>

#include "rt_internal.h"
#include "vmm.h"

struct SpkGraph {
  cudaGraph_t     graph;
  cudaGraphExec_t exec;
};

/* Memory on demand: what vmm.h needs of the device, and the ranges that are reserved, by their first address. */
struct SpkVmm {
  spk_vmm::Context                context;
  std::map<void*, spk_vmm::Slab*> slabs;
};
static_assert(sizeof(SpkVmmInfo) == 32, "SpkVmmInfo is part of the C interface");

/* A failure leaves no CUDA error pending: spk_launched would take it for one of the next kernel's. */
SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  cudaGetLastError();
  if (rt) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(rt->err, sizeof rt->err, fmt, ap);
    va_end(ap);
  }
  return st;
}

/* The runtime's memory on demand, made and opened by the first call that asks. NULL if there is no room for it. */
static SpkVmm* vmm_of(SpkRt* rt) {
  if (!rt->vmm) {
    rt->vmm = new (std::nothrow) SpkVmm();
    if (rt->vmm) rt->vmm->context.open();
  }
  return rt->vmm;
}

/* The reserved range that begins at `dev`, or NULL: memory that was allocated whole. */
static spk_vmm::Slab* slab_at(SpkRt* rt, const void* dev) {
  if (!rt->vmm) return nullptr;
  const auto at = rt->vmm->slabs.find(const_cast<void*>(dev));
  return at == rt->vmm->slabs.end() ? nullptr : at->second;
}

static SpkStatus vmm_failed(SpkRt* rt, const char* what, const spk_vmm::Result& r) {
  return spk_fail(rt, r.status, "%s: %s failed (%d)", what, r.call, r.code);
}

/* Waits for both lanes: inside a fork the stream does not wait for the side's work. */
static cudaError_t wait_for_lanes(SpkRt* rt) {
  const cudaError_t side = cudaStreamSynchronize(rt->side), origin = cudaStreamSynchronize(rt->stream);
  return side != cudaSuccess ? side : origin;
}

static double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

/* SPARKPLUG_KERNEL_TRACE=1: every launch is followed by a stream synchronisation and the wall time
 * since the previous launch returned is charged to the kernel's name; the table goes to stderr
 * when the runtime is destroyed. A debugging aid — the run is slower by one sync per kernel and
 * host time between launches is counted with the kernel that follows it. The sync is also where a
 * kernel's fault comes out, under its own name. */
static SpkStatus trace_launch(SpkRt* rt, const char* what) {
  const cudaError_t e = wait_for_lanes(rt);
  if (e != cudaSuccess) return spk_fail(rt, SPK_E_CUDA, "%s: %s", what, cudaGetErrorString(e));
  const double t = now_seconds();
  int i = 0;
  while (i < rt->trace_n && rt->trace[i].name != what && strcmp(rt->trace[i].name, what) != 0) i++;
  if (i == rt->trace_n) {
    if (i == (int)(sizeof rt->trace / sizeof rt->trace[0])) return SPK_OK;
    rt->trace[i].name = what;
    rt->trace_n++;
  }
  rt->trace[i].launches++;
  rt->trace[i].seconds += t - rt->trace_last;
  rt->trace_last = t;
  return SPK_OK;
}

static void trace_report(SpkRt* rt) {
  if (!rt->tracing || rt->trace_n == 0) return;
  double total = 0;
  for (int i = 0; i < rt->trace_n; i++) total += rt->trace[i].seconds;
  fprintf(stderr, "SPARKPLUG_KERNEL_TRACE: %.3f s in %d kernels (one sync per launch)\n%-28s %10s %12s %10s %7s\n", total, rt->trace_n, "kernel", "launches", "ms", "us/launch",
          "share");
  for (int done = 0; done < rt->trace_n; done++) {
    int best = -1;
    for (int i = 0; i < rt->trace_n; i++)
      if (rt->trace[i].name && (best < 0 || rt->trace[i].seconds > rt->trace[best].seconds)) best = i;
    fprintf(stderr, "%-28s %10llu %12.3f %10.2f %6.1f%%\n", rt->trace[best].name, (unsigned long long)rt->trace[best].launches, rt->trace[best].seconds * 1e3,
            rt->trace[best].seconds * 1e6 / (double)rt->trace[best].launches, 100.0 * rt->trace[best].seconds / total);
    rt->trace[best].name = nullptr;
  }
}

SpkStatus spk_launched(SpkRt* rt, const char* what) {
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return spk_fail(rt, rt->capturing ? SPK_E_CAPTURE : SPK_E_CUDA, "%s: %s", what, cudaGetErrorString(e));
  return rt->tracing && !rt->capturing ? trace_launch(rt, what) : SPK_OK;
}

static int attr(cudaDeviceAttr a) {
  int v = 0;
  if (cudaDeviceGetAttribute(&v, a, 0) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return v;
}

extern "C" SpkStatus spk_rt_probe(SpkDeviceInfo* out) {
  if (!out) return SPK_E_INVALID;
  memset(out, 0, sizeof *out);
  out->abi_version = SPK_ABI_VERSION;
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
    cudaGetLastError();
    return SPK_E_UNSUPPORTED;
  }
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
    cudaGetLastError();
    return SPK_E_CUDA;
  }
  out->cc_major = (uint32_t)p.major;
  out->cc_minor = (uint32_t)p.minor;
  out->sm_count = (uint32_t)p.multiProcessorCount;
  out->total_mem_bytes = (uint64_t)p.totalGlobalMem;
  out->integrated = (uint32_t)attr(cudaDevAttrIntegrated);
  out->can_map_host_memory = (uint32_t)attr(cudaDevAttrCanMapHostMemory);
  out->unified_addressing = (uint32_t)attr(cudaDevAttrUnifiedAddressing);
  out->host_register_supported = (uint32_t)attr(cudaDevAttrHostRegisterSupported);
  out->host_register_read_only_supported = (uint32_t)attr(cudaDevAttrHostRegisterReadOnlySupported);
  out->can_use_host_pointer_for_registered_mem = (uint32_t)attr(cudaDevAttrCanUseHostPointerForRegisteredMem);
  out->pageable_memory_access = (uint32_t)attr(cudaDevAttrPageableMemoryAccess);
  out->pageable_uses_host_page_tables = (uint32_t)attr(cudaDevAttrPageableMemoryAccessUsesHostPageTables);
  out->concurrent_managed_access = (uint32_t)attr(cudaDevAttrConcurrentManagedAccess);
  out->direct_managed_mem_access_from_host = (uint32_t)attr(cudaDevAttrDirectManagedMemAccessFromHost);
  /* reserved[0..4]: sizing facts the kernels' launch plans are derived from (CUDA_KERNELS.md §8.1). */
  out->reserved[0] = (uint32_t)p.regsPerMultiprocessor;
  out->reserved[1] = (uint32_t)p.sharedMemPerMultiprocessor;
  out->reserved[2] = (uint32_t)p.sharedMemPerBlockOptin;
  out->reserved[3] = (uint32_t)p.maxThreadsPerMultiProcessor;
  out->reserved[4] = (uint32_t)p.l2CacheSize;
  strncpy(out->name, p.name, sizeof out->name - 1);
  return SPK_OK;
}

/* Ends a spk_rt_create that failed with `e` and has given back all it had made. */
static SpkStatus not_created(SpkRt* rt, cudaError_t e) {
  cudaGetLastError();
  delete rt;
  return e == cudaErrorMemoryAllocation ? SPK_E_OOM : SPK_E_CUDA;
}

extern "C" SpkStatus spk_rt_create(uint32_t flags, SpkRt** out) {
  if (!out) return SPK_E_INVALID;
  *out = nullptr;
  SpkRt* rt = new (std::nothrow) SpkRt();
  if (!rt) return SPK_E_OOM;
  memset(rt, 0, sizeof *rt);
  SpkStatus s = spk_rt_probe(&rt->info);
  if (s != SPK_OK) {
    delete rt;
    return s;
  }
  rt->sm_count = (int)rt->info.sm_count;
  /* flags bit 0: yield instead of spinning while waiting for the device. The flags must be set
   * before the context exists; a second runtime in the same process keeps the first one's. */
  cudaError_t e = cudaSetDeviceFlags(((flags & 1u) ? cudaDeviceScheduleYield : cudaDeviceScheduleSpin) | cudaDeviceMapHost);
  if (e != cudaSuccess) cudaGetLastError();
  e = cudaSetDevice(0);
  if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking);
  if (e != cudaSuccess) return not_created(rt, e);
  {
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) rt->side_prio = greatest;
    cudaGetLastError();
  }
  e = cudaStreamCreateWithPriority(&rt->side, cudaStreamNonBlocking, rt->side_prio);
  for (int i = 0; e == cudaSuccess && i < SPK_LANE_EVENTS; i++) e = cudaEventCreateWithFlags(&rt->ev[i], cudaEventDisableTiming);
  if (e != cudaSuccess) {
    for (int i = 0; i < SPK_LANE_EVENTS; i++)
      if (rt->ev[i]) cudaEventDestroy(rt->ev[i]);
    if (rt->side) cudaStreamDestroy(rt->side);
    cudaStreamDestroy(rt->stream);
    return not_created(rt, e);
  }
  e = cudaMalloc((void**)&rt->probe_out, 2 * sizeof(unsigned long long));
  if (e == cudaSuccess) {
    e = cudaMalloc(&rt->pick_parts, (size_t)SPK_PICK_PARTS * SPK_PICK_ROWS * 8u);
    if (e != cudaSuccess) cudaFree(rt->probe_out);
  }
  if (e == cudaSuccess) {
    e = cudaMalloc(&rt->screen_scratch, SPK_SCREEN_SCRATCH_BYTES);
    if (e != cudaSuccess) {
      cudaFree(rt->pick_parts);
      cudaFree(rt->probe_out);
    }
  }
  if (e == cudaSuccess) {
    e = cudaMalloc(&rt->linear_parts[0], 2ull * SPK_LINEAR_PARTS_BYTES);
    if (e == cudaSuccess) {
      rt->linear_parts[1] = (char*)rt->linear_parts[0] + SPK_LINEAR_PARTS_BYTES;
    } else {
      cudaFree(rt->screen_scratch);
      cudaFree(rt->pick_parts);
      cudaFree(rt->probe_out);
    }
  }
  if (e == cudaSuccess) {
    e = cudaMalloc(&rt->expert_next, 4u * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES);
    /* On a stream of the launches and waited for: nothing orders the default stream before the first of them. */
    if (e == cudaSuccess) e = cudaMemsetAsync(rt->expert_next, 0, 4u * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES, rt->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(rt->stream);
    if (e != cudaSuccess) {
      cudaFree(rt->expert_next);
      cudaFree(rt->linear_parts[0]);
      cudaFree(rt->screen_scratch);
      cudaFree(rt->pick_parts);
      cudaFree(rt->probe_out);
    }
  }
  if (e != cudaSuccess) {
    for (int i = 0; i < SPK_LANE_EVENTS; i++) cudaEventDestroy(rt->ev[i]);
    cudaStreamDestroy(rt->side);
    cudaStreamDestroy(rt->stream);
    return not_created(rt, e);
  }
  const char* trace = getenv("SPARKPLUG_KERNEL_TRACE");
  rt->tracing = trace && trace[0] && trace[0] != '0';
  const char* no_pdl = getenv("SPARKPLUG_NO_PDL");
  rt->pdl = !(no_pdl && no_pdl[0] && no_pdl[0] != '0');
  rt->trace_last = now_seconds();
  *out = rt;
  return SPK_OK;
}

extern "C" void spk_rt_destroy(SpkRt* rt) {
  if (!rt) return;
  if (rt->capturing) spk_rt_graph_end(rt, nullptr);
  wait_for_lanes(rt);
  trace_report(rt);
  if (rt->vmm) {
    for (auto& held : rt->vmm->slabs) {
      held.second->destroy();
      delete held.second;
    }
    rt->vmm->context.close();
    delete rt->vmm;
  }
  cudaFree(rt->probe_out);
  cudaFree(rt->pick_parts);
  cudaFree(rt->screen_scratch);
  cudaFree(rt->linear_parts[0]);
  cudaFree(rt->expert_next);
  for (int i = 0; i < SPK_LANE_EVENTS; i++) cudaEventDestroy(rt->ev[i]);
  cudaStreamDestroy(rt->side);
  cudaStreamDestroy(rt->stream);
  cudaGetLastError();
  delete rt;
}

extern "C" SpkStatus spk_rt_register(SpkRt* rt, void* host, uint64_t bytes, uint32_t flags, void** dev) {
  if (!rt || !host || !dev || bytes == 0) return spk_fail(rt, SPK_E_INVALID, "spk_rt_register: null argument");
  if (!rt->info.host_register_supported) return spk_fail(rt, SPK_E_UNSUPPORTED, "host registration is not supported on this device");
  unsigned f = (flags & SPK_REG_MAPPED) ? cudaHostRegisterMapped : cudaHostRegisterDefault;
  if (flags & SPK_REG_READ_ONLY) {
    if (rt->info.host_register_read_only_supported) {
      f |= cudaHostRegisterReadOnly;
    } else if (!rt->info.pageable_uses_host_page_tables) {
      /* Without host page tables a read-only mapping cannot be registered without the flag. */
      return spk_fail(rt, SPK_E_UNSUPPORTED, "read-only host registration is not supported on this device");
    }
    /* With host page tables the flag is neither needed nor accepted (GB10: cudaErrorNotSupported). */
  }
  cudaError_t e = cudaHostRegister(host, bytes, f);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, e == cudaErrorNotSupported ? SPK_E_UNSUPPORTED : SPK_E_CUDA, "cudaHostRegister(%p, %llu, %#x): %s", host,
                    (unsigned long long)bytes, f, cudaGetErrorString(e));
  }
  void* d = host;
  if (flags & SPK_REG_MAPPED) {
    e = cudaHostGetDevicePointer(&d, host, 0);
    if (e != cudaSuccess) {
      cudaGetLastError();
      cudaHostUnregister(host);
      return spk_fail(rt, SPK_E_CUDA, "cudaHostGetDevicePointer: %s", cudaGetErrorString(e));
    }
  }
  *dev = d;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_unregister(SpkRt* rt, void* host) {
  if (!rt || !host) return spk_fail(rt, SPK_E_INVALID, "spk_rt_unregister: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "memory unregistered during a graph capture");
  SPK_CUDA(rt, wait_for_lanes(rt));
  SPK_CUDA(rt, cudaHostUnregister(host));
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_alloc(SpkRt* rt, uint64_t bytes, uint32_t mem_class, void** host, void** dev) {
  if (!rt || !host || !dev) return spk_fail(rt, SPK_E_INVALID, "spk_rt_alloc: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "allocation during a graph capture");
  *host = nullptr;
  *dev = nullptr;
  if (bytes == 0) bytes = 1;
  cudaError_t e;
  if (mem_class == SPK_MEM_STAGING) {
    void* p = nullptr;
    e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) {
      cudaGetLastError();
      return spk_fail(rt, e == cudaErrorMemoryAllocation ? SPK_E_OOM : SPK_E_CUDA, "cudaHostAlloc(%llu): %s", (unsigned long long)bytes, cudaGetErrorString(e));
    }
    void* d = nullptr;
    e = cudaHostGetDevicePointer(&d, p, 0);
    if (e != cudaSuccess) {
      cudaGetLastError();
      cudaFreeHost(p);
      return spk_fail(rt, SPK_E_CUDA, "cudaHostGetDevicePointer: %s", cudaGetErrorString(e));
    }
    *host = p;
    *dev = d;
    return SPK_OK;
  }
  if (mem_class != SPK_MEM_STATE && mem_class != SPK_MEM_SCRATCH && mem_class != SPK_MEM_CONTROL)
    return spk_fail(rt, SPK_E_INVALID, "unknown memory class %u", mem_class);
  void* d = nullptr;
  e = cudaMalloc(&d, bytes);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, e == cudaErrorMemoryAllocation ? SPK_E_OOM : SPK_E_CUDA, "cudaMalloc(%llu): %s", (unsigned long long)bytes, cudaGetErrorString(e));
  }
  if (mem_class != SPK_MEM_STATE) {
    /* Scratch and control blocks are small and reused; a defined initial value keeps every run
     * reproducible. State is large and written before it is read (ARCHITECTURE.md §5.2: STATE does not start zeroed). */
    e = cudaMemsetAsync(d, 0, bytes, rt->stream);
    if (e != cudaSuccess) {
      cudaGetLastError();
      cudaFree(d);
      return spk_fail(rt, SPK_E_CUDA, "cudaMemsetAsync: %s", cudaGetErrorString(e));
    }
  }
  *dev = d;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_free(SpkRt* rt, void* dev, uint32_t mem_class) {
  if (!rt) return SPK_E_INVALID;
  if (!dev) return SPK_OK;
  /* To wait for a stream that is captured ends the capture. */
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "memory freed during a graph capture");
  SPK_CUDA(rt, wait_for_lanes(rt));
  if (spk_vmm::Slab* slab = slab_at(rt, dev)) {
    /* A reserved range, whatever class the caller names: its memory goes, and then its addresses. */
    const spk_vmm::Result r = slab->destroy();
    if (!r.ok()) return vmm_failed(rt, "spk_rt_free", r);
    rt->vmm->slabs.erase(dev);
    delete slab;
    return SPK_OK;
  }
  if (mem_class == SPK_MEM_STAGING) {
    SPK_CUDA(rt, cudaFreeHost(dev));
  } else {
    SPK_CUDA(rt, cudaFree(dev));
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_alloc_demand(SpkRt* rt, uint64_t bytes, uint32_t mem_class, void** dev, uint64_t* chunk_bytes) {
  if (!rt || !dev || !chunk_bytes) return spk_fail(rt, SPK_E_INVALID, "spk_rt_alloc_demand: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "allocation during a graph capture");
  *dev = nullptr;
  *chunk_bytes = 0;
  if (mem_class != SPK_MEM_STATE) return spk_fail(rt, SPK_E_INVALID, "memory class %u does not come on demand", mem_class);
  SpkVmm* vmm = vmm_of(rt);
  if (vmm && vmm->context.supported && bytes >= vmm->context.chunk) {
    spk_vmm::Result why;
    spk_vmm::Slab* slab = spk_vmm::Slab::reserve(vmm->context, bytes, &why);
    if (slab) {
      try {
        vmm->slabs.emplace(slab->base(), slab);
      } catch (const std::bad_alloc&) {
        slab->destroy();
        delete slab;
        return spk_fail(rt, SPK_E_OOM, "spk_rt_alloc_demand: no room for the books of a range");
      }
      *dev = slab->base();
      *chunk_bytes = slab->chunk_bytes();
      return SPK_OK;
    }
    /* No addresses to reserve: the memory is asked for whole, and that call says what it has to say. */
  }
  void* host = nullptr;
  SPK_TRY(spk_rt_alloc(rt, bytes, SPK_MEM_STATE, &host, dev));
  /* As memory on demand is when it comes. */
  const cudaError_t e = cudaMemsetAsync(*dev, 0, bytes ? bytes : 1, rt->stream);
  if (e != cudaSuccess) {
    cudaGetLastError();
    cudaFree(*dev);
    *dev = nullptr;
    return spk_fail(rt, SPK_E_CUDA, "cudaMemsetAsync: %s", cudaGetErrorString(e));
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_commit_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes) {
  if (!rt || !dev) return spk_fail(rt, SPK_E_INVALID, "spk_rt_commit_range: null argument");
  spk_vmm::Slab* slab = slab_at(rt, dev);
  if (!slab) return SPK_OK;
  if (!slab->holds(offset, bytes))
    return spk_fail(rt, SPK_E_INVALID, "spk_rt_commit_range: %llu + %llu bytes of a range of %llu", (unsigned long long)offset,
                    (unsigned long long)bytes, (unsigned long long)slab->bytes());
  if (bytes == 0 || slab->mapped_in_front(offset, bytes)) return SPK_OK;
  if (rt->capturing || rt->forked) {
    /* Nothing may be mapped or zeroed now. A range that needs neither is as good as committed. */
    if (slab->mapped(offset, bytes)) return SPK_OK;
    return rt->capturing ? spk_fail(rt, SPK_E_CAPTURE, "memory committed during a graph capture")
                         : spk_fail(rt, SPK_E_INVALID, "memory committed inside a fork");
  }
  const spk_vmm::Result r = slab->ensure_mapped(offset, bytes, rt->stream);
  return r.ok() ? SPK_OK : vmm_failed(rt, "spk_rt_commit_range", r);
}

extern "C" SpkStatus spk_rt_release_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes) {
  if (!rt || !dev) return spk_fail(rt, SPK_E_INVALID, "spk_rt_release_range: null argument");
  spk_vmm::Slab* slab = slab_at(rt, dev);
  if (!slab) return SPK_OK;
  if (!slab->holds(offset, bytes))
    return spk_fail(rt, SPK_E_INVALID, "spk_rt_release_range: %llu + %llu bytes of a range of %llu", (unsigned long long)offset,
                    (unsigned long long)bytes, (unsigned long long)slab->bytes());
  /* To wait for a stream that is captured ends the capture. */
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "memory released during a graph capture");
  /* Both lanes: the side's kernels read the same state. */
  SPK_CUDA(rt, wait_for_lanes(rt));
  const spk_vmm::Result r = slab->release_range(offset, bytes, rt->stream);
  return r.ok() ? SPK_OK : vmm_failed(rt, "spk_rt_release_range", r);
}

extern "C" SpkStatus spk_rt_zero_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes) {
  if (!rt || !dev) return spk_fail(rt, SPK_E_INVALID, "spk_rt_zero_range: null argument");
  if (bytes == 0) return SPK_OK;
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "memory zeroed during a graph capture");
  const cudaStream_t stream = rt->lane ? rt->side : rt->stream;
  if (spk_vmm::Slab* slab = slab_at(rt, dev)) {
    const spk_vmm::Result r = slab->zero_range(offset, bytes, stream);
    return r.ok() ? SPK_OK : vmm_failed(rt, "spk_rt_zero_range", r);
  }
  SPK_CUDA(rt, cudaMemsetAsync(static_cast<char*>(dev) + offset, 0, bytes, stream));
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_vmm_probe(SpkRt* rt, SpkVmmInfo* out) {
  if (!rt || !out) return spk_fail(rt, SPK_E_INVALID, "spk_rt_vmm_probe: null argument");
  *out = SpkVmmInfo{};
  const SpkVmm* vmm = vmm_of(rt);
  if (!vmm) return spk_fail(rt, SPK_E_OOM, "spk_rt_vmm_probe: no room for the driver's entry points");
  if (!vmm->context.supported) {
    /* Not an error; spk_rt_last_error says why for whoever asks. */
    snprintf(rt->err, sizeof rt->err, "memory on demand: %s", vmm->context.why);
    return SPK_OK;
  }
  out->supported = 1;
  out->chunk_bytes = vmm->context.chunk;
  out->slabs = (uint32_t)vmm->slabs.size();
  for (const auto& held : vmm->slabs) {
    out->reserved_bytes += held.second->reserved_bytes();
    out->committed_bytes += held.second->committed_bytes();
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_vmm_limit(SpkRt* rt, uint64_t bytes) {
  if (!rt) return SPK_E_INVALID;
  SpkVmm* vmm = vmm_of(rt);
  if (!vmm) return spk_fail(rt, SPK_E_OOM, "spk_rt_vmm_limit: no room for the driver's entry points");
  /* A device that allocates everything whole has nothing to limit. */
  if (vmm->context.supported) vmm->context.limit.store(bytes ? bytes / vmm->context.chunk : UINT64_MAX, std::memory_order_relaxed);
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_copy(SpkRt* rt, void* dst, const void* src, uint64_t bytes) {
  if (!rt || !dst || !src) return spk_fail(rt, SPK_E_INVALID, "spk_rt_copy: null argument");
  if (bytes == 0) return SPK_OK;
  /* Unified addressing: the runtime infers the direction from the two pointers. */
  cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, rt->lane ? rt->side : rt->stream);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, rt->capturing ? SPK_E_CAPTURE : SPK_E_CUDA, "cudaMemcpyAsync(%llu): %s", (unsigned long long)bytes, cudaGetErrorString(e));
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_advise(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t advice) {
  if (!rt || !dev) return spk_fail(rt, SPK_E_INVALID, "spk_rt_advise: null argument");
  if (advice != SPK_ADVISE_READ_MOSTLY) return spk_fail(rt, SPK_E_INVALID, "unknown advice %u", advice);
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  cudaError_t e = cudaMemAdvise(dev, bytes, cudaMemAdviseSetReadMostly, loc);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, e == cudaErrorNotSupported || e == cudaErrorInvalidValue ? SPK_E_UNSUPPORTED : SPK_E_CUDA, "cudaMemAdvise: %s", cudaGetErrorString(e));
  }
  return SPK_OK;
}

static void reset_lanes(SpkRt* rt) {
  rt->lane = 0;
  rt->forked = rt->room = 0;
}

extern "C" SpkStatus spk_rt_graph_begin(SpkRt* rt) {
  if (!rt) return SPK_E_INVALID;
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "a capture is already open");
  if (rt->forked) return spk_fail(rt, SPK_E_CAPTURE, "a capture inside a fork");
  cudaError_t e = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeThreadLocal);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, SPK_E_CAPTURE, "cudaStreamBeginCapture: %s", cudaGetErrorString(e));
  }
  rt->capturing = 1;
  return SPK_OK;
}

/* What is launched on `to` from here on runs after all that `from` has been given. A wait binds to the latest
 * record of its event, so the event is free again as soon as the wait is issued: the pool goes round.
 *
 * A failure leaves no CUDA error pending: spk_launched would take it for one of the next kernel's. During a
 * capture it costs the capture and not the device, so the caller can launch the same program instead. */
static SpkStatus order_after(SpkRt* rt, cudaStream_t from, cudaStream_t to, const char* what) {
  const cudaEvent_t ev = rt->ev[rt->ev_next++ % SPK_LANE_EVENTS];
  cudaError_t e = cudaEventRecord(ev, from);
  if (e == cudaSuccess) e = cudaStreamWaitEvent(to, ev, 0);
  if (e == cudaSuccess) return SPK_OK;
  cudaGetLastError();
  return spk_fail(rt, rt->capturing ? SPK_E_CAPTURE : SPK_E_CUDA, "%s: %s", what, cudaGetErrorString(e));
}

/* Dual stream (ADR-013 §3). The fork records on the stream and makes the side wait: from here the
 * side may run beside the stream, and in a capture that wait is what brings the side into the
 * graph. The join records on the side and makes the stream wait; every fork is joined before a
 * capture ends (cudaErrorStreamCaptureUnjoined otherwise) and before anything the host orders on
 * the stream alone. The lane picks the stream launches go to (spk_stream). One that fails changes
 * nothing: after a failed fork there is none, after a failed join it is still open. */
extern "C" SpkStatus spk_rt_fork(SpkRt* rt) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, !rt->forked, "a fork inside a fork");
  SPK_TRY(order_after(rt, rt->stream, rt->side, "the fork's event"));
  rt->forked = rt->room = 1;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_lane(SpkRt* rt, uint32_t side) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, !side || rt->forked, "the side lane outside a fork");
  rt->lane = side ? 1 : 0;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_linear_fp8(SpkRt* rt, void* q, uint64_t bytes) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, !rt->forked && !rt->capturing, "spk_rt_linear_fp8 inside a fork or a capture");
  SPK_REQUIRE(rt, ((uintptr_t)q & 15u) == 0 && (q || bytes == 0), "spk_rt_linear_fp8: scratch that is not aligned to 16 bytes, or bytes without it");
  rt->fp8_q = q;
  rt->fp8_bytes = q ? bytes : 0;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_join(SpkRt* rt) {
  if (!rt) return SPK_E_INVALID;
  SPK_REQUIRE(rt, rt->forked, "a join without a fork");
  SPK_TRY(order_after(rt, rt->side, rt->stream, "the join's event"));
  reset_lanes(rt);
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_graph_end(SpkRt* rt, SpkGraph** out) {
  if (!rt) return spk_fail(rt, SPK_E_INVALID, "spk_rt_graph_end: null argument");
  if (!rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "no capture is open");
  /* Even an invalidated capture must end on the origin. Eager launches can follow
   * immediately, without another graph_begin to restore the main lane. */
  const bool unjoined = rt->forked;
  rt->capturing = 0;
  reset_lanes(rt);
  cudaGraph_t g = nullptr;
  cudaError_t e = cudaStreamEndCapture(rt->stream, &g);
  if (e != cudaSuccess || !g) {
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    return spk_fail(rt, SPK_E_CAPTURE, "cudaStreamEndCapture: %s", cudaGetErrorString(e));
  }
  if (!out || unjoined) {
    cudaGraphDestroy(g);
    cudaGetLastError();  /* A failed operation can still be pending after a successful end. */
    return out ? spk_fail(rt, SPK_E_CAPTURE, "capture ended inside a fork") : SPK_OK;
  }
  cudaGraphExec_t x = nullptr;
  e = cudaGraphInstantiate(&x, g, rt->side_prio ? cudaGraphInstantiateFlagUseNodePriority : 0);
  if (e != cudaSuccess) {
    cudaGetLastError();
    cudaGraphDestroy(g);
    return spk_fail(rt, SPK_E_CAPTURE, "cudaGraphInstantiate: %s", cudaGetErrorString(e));
  }
  SpkGraph* sg = new (std::nothrow) SpkGraph();
  if (!sg) {
    cudaGraphExecDestroy(x);
    cudaGraphDestroy(g);
    return SPK_E_OOM;
  }
  sg->graph = g;
  sg->exec = x;
  *out = sg;
  return SPK_OK;
}

extern "C" SpkStatus spk_rt_graph_launch(SpkRt* rt, SpkGraph* g) {
  if (!rt || !g) return spk_fail(rt, SPK_E_INVALID, "spk_rt_graph_launch: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "graph launch during a capture");
  SPK_REQUIRE(rt, !rt->forked, "a graph launch inside a fork");
  SPK_CUDA(rt, cudaGraphLaunch(g->exec, rt->stream));
  return SPK_OK;
}

extern "C" void spk_rt_graph_destroy(SpkRt* rt, SpkGraph* g) {
  if (!g) return;
  if (rt) wait_for_lanes(rt);
  cudaGraphExecDestroy(g->exec);
  cudaGraphDestroy(g->graph);
  cudaGetLastError();
  delete g;
}

extern "C" SpkStatus spk_rt_sync(SpkRt* rt) {
  if (!rt) return SPK_E_INVALID;
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "synchronisation during a graph capture");
  const cudaError_t e = wait_for_lanes(rt);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, SPK_E_CUDA, "cudaStreamSynchronize: %s", cudaGetErrorString(e));
  }
  return SPK_OK;
}

extern "C" const char* spk_rt_last_error(SpkRt* rt) { return rt ? rt->err : "no runtime"; }

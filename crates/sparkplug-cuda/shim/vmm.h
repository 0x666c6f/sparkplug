/* vmm.h — device memory that comes when it is needed, for rt.cpp alone.
 *
 * A slab is a range of device addresses that is reserved once and keeps its place for as long as it lives, so that
 * a CUDA graph may hold a pointer into it from before the memory is there. Memory comes and goes in chunks of one
 * size (Context::chunk: the driver's granularity, at least 2 MiB): ensure_mapped gives the chunks under a byte
 * range their memory, zeroed, and release_range takes it from the chunks that lie in a range whole. What was never
 * mapped, or no longer is, costs address space and nothing else.
 *
 * The driver's functions are found through the runtime (cudaGetDriverEntryPointByVersion) and called through
 * pointers: <cuda.h> gives their types, and no symbol of libcuda is linked.
 *
 * Threads: a slab's own calls exclude each other, and ensure_mapped on a range that is mapped takes no lock. Who
 * may still be using memory that release_range or destroy takes away is the caller's to know; both wait for the
 * stream they are given and for nothing else.
 */
#ifndef SPARKPLUG_VMM_H
#define SPARKPLUG_VMM_H

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <vector>

#include "sparkplug_cuda.h"

namespace spk_vmm {

/* The entry points as CUDA 12.0 has them: every later driver answers for that version. */
constexpr unsigned kDriverVersion = 12000;
/* A chunk is no smaller, whatever the granularity: a handle a megabyte is plenty of handles. */
constexpr uint64_t kMinChunkBytes = 2ull << 20;

/* What a call came to: SPK_OK, or the status with the call that failed and what it returned. */
struct Result {
  SpkStatus   status = SPK_OK;
  const char* call = "";
  int         code = 0;
  bool ok() const { return status == SPK_OK; }
};
inline Result failed(SpkStatus status, const char* call, int code) { return Result{status, call, code}; }

/* The driver knows an entry point by the name of the API, not by the symbol the header may rename it to (cuX
 * as a macro for cuX_v2): a GB10 with driver 13.0 has no "cuDevicePrimaryCtxRelease_v2". SPK_VMM_SYMBOL is that
 * symbol, for a driver that should know only it. */
#define SPK_VMM_SYMBOL_(fn) #fn
#define SPK_VMM_SYMBOL(fn) SPK_VMM_SYMBOL_(fn)
#define SPK_VMM_FIND(member, fn) find(#fn, &member)

/* The driver, as far as slabs need it. */
struct Driver {
  decltype(&::cuDeviceGet)                   device_get = nullptr;
  decltype(&::cuDeviceGetAttribute)          device_attribute = nullptr;
  decltype(&::cuDevicePrimaryCtxRetain)      context_retain = nullptr;
  decltype(&::cuDevicePrimaryCtxRelease)     context_release = nullptr;
  decltype(&::cuCtxSetCurrent)               context_set_current = nullptr;
  decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
  decltype(&::cuMemAddressReserve)           address_reserve = nullptr;
  decltype(&::cuMemAddressFree)              address_free = nullptr;
  decltype(&::cuMemCreate)                   create = nullptr;
  decltype(&::cuMemRelease)                  release = nullptr;
  decltype(&::cuMemMap)                      map = nullptr;
  decltype(&::cuMemUnmap)                    unmap = nullptr;
  decltype(&::cuMemSetAccess)                set_access = nullptr;

  /* The first entry point that was not found, or NULL. */
  const char* missing = nullptr;

  template <class F>
  bool lookup(const char* name, F* out) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &fn, kDriverVersion, cudaEnableDefault, &found);
    if (e != cudaSuccess || found != cudaDriverEntryPointSuccess || !fn) {
      cudaGetLastError();
      return false;
    }
    *out = reinterpret_cast<F>(fn);
    return true;
  }

  template <class F>
  void find(const char* name, F* out) {
    if (!lookup(name, out) && !missing) missing = name;
  }

  bool load() {
    SPK_VMM_FIND(device_get, cuDeviceGet);
    SPK_VMM_FIND(device_attribute, cuDeviceGetAttribute);
    SPK_VMM_FIND(context_retain, cuDevicePrimaryCtxRetain);
    SPK_VMM_FIND(context_set_current, cuCtxSetCurrent);
    SPK_VMM_FIND(granularity, cuMemGetAllocationGranularity);
    SPK_VMM_FIND(address_reserve, cuMemAddressReserve);
    SPK_VMM_FIND(address_free, cuMemAddressFree);
    SPK_VMM_FIND(create, cuMemCreate);
    SPK_VMM_FIND(release, cuMemRelease);
    SPK_VMM_FIND(map, cuMemMap);
    SPK_VMM_FIND(unmap, cuMemUnmap);
    SPK_VMM_FIND(set_access, cuMemSetAccess);
    /* Not needed to give memory: without it the context that was retained stays until the process ends, as the
     * runtime's own hold on it does. */
    if (!lookup("cuDevicePrimaryCtxRelease", &context_release)) lookup(SPK_VMM_SYMBOL(cuDevicePrimaryCtxRelease), &context_release);
    return !missing;
  }
};

#undef SPK_VMM_FIND

/* The device of the calling thread's runtime, and whether its driver maps memory on demand. Opened once; a
 * context that is not supported says why, and every slab is then its caller's to allocate otherwise. */
struct Context {
  Driver              driver;
  bool                supported = false;
  bool                retained = false;
  CUdevice            device = 0;
  CUcontext           context = nullptr;
  uint64_t            chunk = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc     access = {};
  char                why[160] = "not opened";
  /* Chunks that have memory, over all slabs, and how many there may be: a chunk past the limit finds none, as on
   * a device that has run out. The limit is for whoever wants less than the machine has, and for the tests of
   * exactly that on a machine nobody should run out of memory on. */
  mutable std::atomic<uint64_t> held{0};
  std::atomic<uint64_t>         limit{UINT64_MAX};

  bool refuse(const char* what, int code) {
    snprintf(why, sizeof why, "%s (%d)", what, code);
    return false;
  }

  bool open() {
    const char* off = getenv("SPARKPLUG_NO_VMM");
    if (off && off[0] == '1') return refuse("turned off by SPARKPLUG_NO_VMM", 1);
    if (!driver.load()) {
      snprintf(why, sizeof why, "the driver has no entry point %s", driver.missing);
      return false;
    }
    int ordinal = 0;
    const cudaError_t current = cudaGetDevice(&ordinal);
    if (current != cudaSuccess) {
      cudaGetLastError();
      return refuse("cudaGetDevice", (int)current);
    }
    CUresult e = driver.device_get(&device, ordinal);
    if (e != CUDA_SUCCESS) return refuse("cuDeviceGet", (int)e);
    int maps = 0;
    e = driver.device_attribute(&maps, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
    if (e != CUDA_SUCCESS) return refuse("cuDeviceGetAttribute", (int)e);
    if (!maps) return refuse("the device does not map memory to reserved addresses", 0);
    /* The runtime's own context, for the driver calls of whichever thread makes them. */
    e = driver.context_retain(&context, device);
    if (e != CUDA_SUCCESS) return refuse("cuDevicePrimaryCtxRetain", (int)e);
    retained = true;
    e = driver.context_set_current(context);
    if (e != CUDA_SUCCESS) return refuse("cuCtxSetCurrent", (int)e);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ordinal;
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t least = 0;
    e = driver.granularity(&least, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (e != CUDA_SUCCESS || least == 0) return refuse("cuMemGetAllocationGranularity", (int)e);
    /* The smallest multiple of the granularity that is a chunk. */
    chunk = (kMinChunkBytes + least - 1) / least * least;
    why[0] = 0;
    supported = true;
    return true;
  }

  /* After the last slab. */
  void close() {
    if (retained && driver.context_release) driver.context_release(device);
    retained = false;
    supported = false;
  }

  /* The driver's calls act on the calling thread's current context. */
  bool enter() const { return driver.context_set_current(context) == CUDA_SUCCESS; }
};

/* A reserved range of device addresses and the chunks of it that have memory. */
class Slab {
 public:
  /* Reserves the addresses of `bytes` bytes, a whole number of chunks, aligned to a chunk. NULL if they cannot
   * be had (`*why` says what failed), and then nothing is held. */
  static Slab* reserve(const Context& c, uint64_t bytes, Result* why) {
    if (!c.supported || bytes == 0 || bytes > UINT64_MAX - c.chunk) {
      *why = failed(SPK_E_INVALID, "Slab::reserve", 0);
      return nullptr;
    }
    const uint64_t chunks = (bytes + c.chunk - 1) / c.chunk;
    Slab* s = new (std::nothrow) Slab(c, bytes);
    if (!s || !s->book(chunks)) {
      delete s;
      *why = failed(SPK_E_OOM, "the books of a slab", 0);
      return nullptr;
    }
    if (!c.enter()) {
      delete s;
      *why = failed(SPK_E_CUDA, "cuCtxSetCurrent", 0);
      return nullptr;
    }
    const CUresult e = c.driver.address_reserve(&s->base_, chunks * c.chunk, c.chunk, 0, 0);
    if (e != CUDA_SUCCESS || s->base_ == 0 || s->base_ % c.chunk != 0) {
      if (e == CUDA_SUCCESS && s->base_ != 0) c.driver.address_free(s->base_, chunks * c.chunk);
      delete s;
      *why = failed(e == CUDA_ERROR_OUT_OF_MEMORY ? SPK_E_OOM : SPK_E_CUDA, "cuMemAddressReserve", (int)e);
      return nullptr;
    }
    return s;
  }

  void*    base() const { return reinterpret_cast<void*>(static_cast<uintptr_t>(base_)); }
  uint64_t bytes() const { return bytes_; }
  uint64_t chunk_bytes() const { return chunk_; }
  uint64_t reserved_bytes() const { return chunk_ * mapped_.size(); }
  uint64_t committed_bytes() const { return chunk_ * committed_chunks_.load(std::memory_order_relaxed); }
  bool     holds(uint64_t offset, uint64_t len) const { return offset <= bytes_ && len <= bytes_ - offset; }

  /* Whether all of [offset, offset + len) is known to have memory without a look at the chunks: the range lies in
   * the mapped bytes at the front of the slab. One load, no lock. */
  bool mapped_in_front(uint64_t offset, uint64_t len) const { return offset + len <= front_.load(std::memory_order_acquire); }

  /* Gives every chunk under [offset, offset + len) its memory. The chunks that are new are zeroed on `stream`, a
   * run of neighbours with one call, behind whatever the stream holds: a kernel launched on it afterwards finds
   * zeros. If any of them cannot be had, none is: those this call made are unmapped and released again, the slab
   * is as it was, and the status is SPK_E_OOM. A zeroing that the stream refuses is SPK_E_CUDA, after the same
   * way back; and so is a way back on which the driver would not unmap a chunk, which then stays mapped and in
   * the books, with whatever it holds. */
  Result ensure_mapped(uint64_t offset, uint64_t len, cudaStream_t stream) {
    if (!holds(offset, len)) return failed(SPK_E_INVALID, "Slab::ensure_mapped", 0);
    if (len == 0 || mapped_in_front(offset, len)) return Result{};
    std::lock_guard<std::mutex> lock(mutex_);
    if (!c_.enter()) return failed(SPK_E_CUDA, "cuCtxSetCurrent", 0);
    const size_t first = offset / chunk_, end = (offset + len + chunk_ - 1) / chunk_;
    size_t fresh = 0; /* chunks of this call, marked in fresh_ */
    Result r, back;
    for (size_t i = first; i < end && r.ok(); i++) {
      if (mapped_[i]) continue;
      /* A chunk may still have the memory it had: the driver unmapped it and would not release it. */
      CUresult e = CUDA_SUCCESS;
      if (!handles_[i]) {
        if (c_.held.load(std::memory_order_relaxed) >= c_.limit.load(std::memory_order_relaxed)) {
          r = failed(SPK_E_OOM, "the limit on memory on demand", 0);
          break;
        }
        e = c_.driver.create(&handles_[i], chunk_, &c_.prop, 0);
        if (e == CUDA_SUCCESS) c_.held.fetch_add(1, std::memory_order_relaxed);
      }
      if (e != CUDA_SUCCESS) {
        handles_[i] = 0;
        r = failed(SPK_E_OOM, "cuMemCreate", (int)e);
        break;
      }
      e = c_.driver.map(at(i), chunk_, 0, handles_[i], 0);
      if (e != CUDA_SUCCESS) {
        drop(i);
        r = failed(SPK_E_OOM, "cuMemMap", (int)e);
        break;
      }
      mapped_[i] = fresh_[i] = 1;
      fresh++;
      e = c_.driver.set_access(at(i), chunk_, &c_.access, 1);
      if (e != CUDA_SUCCESS) r = failed(SPK_E_OOM, "cuMemSetAccess", (int)e);
    }
    bool queued = false;
    for (size_t i = first; i < end && r.ok(); i++) {
      if (!fresh_[i]) continue;
      size_t run = i + 1;
      while (run < end && fresh_[run]) run++;
      const cudaError_t e = cudaMemsetAsync(pointer(i), 0, (run - i) * chunk_, stream);
      if (e != cudaSuccess) {
        cudaGetLastError();
        r = failed(SPK_E_CUDA, "cudaMemsetAsync", (int)e);
      }
      queued = true;
      i = run - 1;
    }
    if (!r.ok() && queued && cudaStreamSynchronize(stream) != cudaSuccess) cudaGetLastError();
    for (size_t i = first; i < end && fresh; i++) {
      if (!fresh_[i]) continue;
      fresh_[i] = 0;
      fresh--;
      if (r.ok()) {
        committed_chunks_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      /* The way back. */
      const CUresult e = c_.driver.unmap(at(i), chunk_);
      if (e != CUDA_SUCCESS) {
        committed_chunks_.fetch_add(1, std::memory_order_relaxed);
        back = failed(SPK_E_CUDA, "cuMemUnmap", (int)e);
        continue;
      }
      mapped_[i] = 0;
      drop(i);
    }
    if (r.ok()) advance_front();
    return back.ok() ? r : back;
  }

  /* Takes the memory of every chunk that lies whole in [offset, offset + len): a chunk the range begins or ends
   * in keeps its memory and its bytes, but for the last chunk of a range that goes to the end of the slab. Waits
   * for `stream` first, if anything goes at all, so that nothing launched on it still reads or writes there. The
   * addresses stay reserved. A chunk the driver would not unmap stays mapped, and the status is SPK_E_CUDA. */
  Result release_range(uint64_t offset, uint64_t len, cudaStream_t stream) {
    if (!holds(offset, len)) return failed(SPK_E_INVALID, "Slab::release_range", 0);
    const size_t first = (offset + chunk_ - 1) / chunk_;
    const size_t end = offset + len == bytes_ ? mapped_.size() : (offset + len) / chunk_;
    if (len == 0 || first >= end) return Result{};
    std::lock_guard<std::mutex> lock(mutex_);
    size_t going = 0;
    for (size_t i = first; i < end; i++) going += mapped_[i];
    if (!going) return Result{};
    if (!c_.enter()) return failed(SPK_E_CUDA, "cuCtxSetCurrent", 0);
    const cudaError_t waited = cudaStreamSynchronize(stream);
    if (waited != cudaSuccess) {
      cudaGetLastError();
      return failed(SPK_E_CUDA, "cudaStreamSynchronize", (int)waited);
    }
    /* First the front: nobody takes for mapped what is about to go. */
    if (front_.load(std::memory_order_relaxed) > first * chunk_) front_.store(first * chunk_, std::memory_order_release);
    Result r;
    for (size_t i = first; i < end; i++) {
      if (!mapped_[i]) continue;
      CUresult e = c_.driver.unmap(at(i), chunk_);
      if (e != CUDA_SUCCESS) {
        if (r.ok()) r = failed(SPK_E_CUDA, "cuMemUnmap", (int)e);
        continue;
      }
      mapped_[i] = 0;
      committed_chunks_.fetch_sub(1, std::memory_order_relaxed);
      e = drop(i);
      if (e != CUDA_SUCCESS && r.ok()) r = failed(SPK_E_CUDA, "cuMemRelease", (int)e);
    }
    return r;
  }

  /* Zeroes what of [offset, offset + len) has memory, on `stream`; the rest is zeroed when its memory comes. */
  Result zero_range(uint64_t offset, uint64_t len, cudaStream_t stream) {
    if (!holds(offset, len)) return failed(SPK_E_INVALID, "Slab::zero_range", 0);
    if (len == 0) return Result{};
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t last = offset + len;
    const size_t first = offset / chunk_, end = (last + chunk_ - 1) / chunk_;
    for (size_t i = first; i < end; i++) {
      if (!mapped_[i]) continue;
      size_t run = i + 1;
      while (run < end && mapped_[run]) run++;
      const uint64_t from = i * chunk_ > offset ? i * chunk_ : offset, to = run * chunk_ < last ? run * chunk_ : last;
      const cudaError_t e = cudaMemsetAsync(static_cast<char*>(base()) + from, 0, to - from, stream);
      if (e != cudaSuccess) {
        cudaGetLastError();
        return failed(SPK_E_CUDA, "cudaMemsetAsync", (int)e);
      }
      i = run - 1;
    }
    return Result{};
  }

  /* Whether every chunk under [offset, offset + len) has memory, wherever in the slab it lies. */
  bool mapped(uint64_t offset, uint64_t len) {
    if (!holds(offset, len)) return false;
    if (len == 0 || mapped_in_front(offset, len)) return true;
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = offset / chunk_, end = (offset + len + chunk_ - 1) / chunk_; i < end; i++) {
      if (!mapped_[i]) return false;
    }
    return true;
  }

  /* Unmaps what is mapped, releases its memory and gives the addresses back; the caller has waited for whoever
   * used them. If the driver refuses any of it the status is SPK_E_CUDA, and what could not go is still held:
   * the call may be made again. After SPK_OK the slab holds nothing and is the caller's to delete. */
  Result destroy() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!c_.enter()) return failed(SPK_E_CUDA, "cuCtxSetCurrent", 0);
    front_.store(0, std::memory_order_release);
    Result r;
    for (size_t i = 0; i < mapped_.size(); i++) {
      if (!mapped_[i]) continue;
      CUresult e = c_.driver.unmap(at(i), chunk_);
      if (e != CUDA_SUCCESS) {
        if (r.ok()) r = failed(SPK_E_CUDA, "cuMemUnmap", (int)e);
        continue;
      }
      mapped_[i] = 0;
      committed_chunks_.fetch_sub(1, std::memory_order_relaxed);
    }
    /* And the memory of every chunk that is not mapped, this call's and what an earlier one could not release. */
    for (size_t i = 0; i < mapped_.size(); i++) {
      if (mapped_[i] || !handles_[i]) continue;
      const CUresult e = drop(i);
      if (e != CUDA_SUCCESS && r.ok()) r = failed(SPK_E_CUDA, "cuMemRelease", (int)e);
    }
    if (!r.ok() || !base_) return r;
    const CUresult e = c_.driver.address_free(base_, reserved_bytes());
    if (e != CUDA_SUCCESS) return failed(SPK_E_CUDA, "cuMemAddressFree", (int)e);
    base_ = 0;
    return r;
  }

 private:
  Slab(const Context& c, uint64_t bytes) : c_(c), bytes_(bytes), chunk_(c.chunk) {}
  Slab(const Slab&) = delete;
  Slab& operator=(const Slab&) = delete;

  bool book(uint64_t chunks) {
    try {
      handles_.assign(chunks, 0);
      mapped_.assign(chunks, 0);
      fresh_.assign(chunks, 0);
    } catch (const std::bad_alloc&) {
      return false;
    }
    return true;
  }
  /* Releases the memory of a chunk that is not mapped. One the driver will not release keeps its handle: the
   * chunk takes that memory again when it is next mapped, or destroy tries once more. */
  CUresult drop(size_t chunk) {
    const CUresult e = c_.driver.release(handles_[chunk]);
    if (e == CUDA_SUCCESS) {
      handles_[chunk] = 0;
      c_.held.fetch_sub(1, std::memory_order_relaxed);
    }
    return e;
  }
  CUdeviceptr at(size_t chunk) const { return base_ + chunk * chunk_; }
  void*       pointer(size_t chunk) const { return static_cast<char*>(base()) + chunk * chunk_; }
  /* The mapped chunks at the front, in bytes, after more were mapped. */
  void advance_front() {
    size_t i = front_.load(std::memory_order_relaxed) / chunk_;
    while (i < mapped_.size() && mapped_[i]) i++;
    front_.store(i * chunk_, std::memory_order_release);
  }

  const Context&                            c_;
  CUdeviceptr                               base_ = 0;
  const uint64_t                            bytes_;
  const uint64_t                            chunk_;
  std::mutex                                mutex_;
  std::vector<CUmemGenericAllocationHandle> handles_; /* 0: the chunk has no memory, mapped or not */
  std::vector<unsigned char>                mapped_;
  std::vector<unsigned char>                fresh_; /* all zero between calls */
  std::atomic<uint64_t>                     front_{0};
  std::atomic<uint64_t>                     committed_chunks_{0};
};

}  // namespace spk_vmm

#endif /* SPARKPLUG_VMM_H */

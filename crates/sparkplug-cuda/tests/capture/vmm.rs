//! Memory on demand as rt.cpp and `shim/vmm.h` give it, over the driver of `cuda.h`: host memory in which an address
//! without memory holds 0xDB, memory that was just mapped 0xA5, and a write to the first is a fault.
use super::*;
use crate::ffi::SpkVmmInfo;
use crate::vmm::VmmOps;

/// The chunk that vmm.h makes of the stub's granules of 64 KiB.
const CHUNK: u64 = 2 << 20;
const UNMAPPED: u8 = 0xDB;

/// `driver::Calls` and `driver::Live` in `cuda.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Calls {
    reserved: i32,
    freed: i32,
    created: i32,
    released: i32,
    mapped: i32,
    unmapped: i32,
    accessible: i32,
    wrong: i32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Live {
    ranges: u64,
    handles: u64,
    mappings: u64,
    bytes: u64,
    contexts: u64,
}
/// `driver::Call`.
const RESERVE: i32 = 0;
const CREATE: i32 = 1;
const MAP: i32 = 2;
const ACCESS: i32 = 3;
const UNMAP: i32 = 4;
const RELEASE: i32 = 5;
const FREE: i32 = 6;

unsafe extern "C" {
    safe fn vmm_absent();
    safe fn vmm_hide_entry_in(lookups: i32);
    safe fn vmm_no_release();
    safe fn vmm_budget(bytes: u64);
    safe fn vmm_fail_in(call: i32, calls: i32);
    safe fn vmm_version_asked() -> u32;
    safe fn vmm_calls() -> Calls;
    safe fn vmm_live() -> Live;
    safe fn fail_next_memset();
    safe fn device_faults() -> i32;
    fn next_op(out: *mut [i32; 3]) -> bool;
}

/// `OpSync` in `cuda_runtime.h`: the host waits for a stream.
const OP_SYNC: i32 = 4;

/// The kind and the stream of what the streams were given since the last call, in issue order.
fn given() -> Vec<(i32, i32)> {
    let next = || {
        let mut op = [0; 3];
        // SAFETY: a StreamOp is three ints.
        unsafe { next_op(&mut op) }.then_some((op[0], op[1]))
    };
    std::iter::from_fn(next).collect()
}

fn device() -> Device {
    let d = Device::create().unwrap();
    vmm_calls();
    d
}

/// A range of `chunks` chunks and `extra` bytes.
fn range(d: &mut Device, chunks: u64, extra: u64) -> Dev {
    let (base, chunk) = d.reserve(chunks * CHUNK + extra).unwrap();
    assert_eq!((chunk, base % CHUNK), (CHUNK, 0));
    base
}

fn bytes(d: &mut Device, at: Dev, len: u64) -> Vec<u8> {
    let mut out = vec![0; len as usize];
    d.read(at, &mut out).unwrap();
    out
}

fn all(d: &mut Device, at: Dev, len: u64, byte: u8) -> bool {
    bytes(d, at, len).iter().all(|&b| b == byte)
}

/// Nothing the driver refuses was asked of it, and no kernel or copy wrote where there was no memory.
fn sound() {
    assert_eq!((vmm_calls().wrong, device_faults()), (0, 0));
}

/// The driver is found through the runtime, entry point by entry point, as CUDA 12.0 has them. No symbol of it
/// is linked: `cuda.h` declares the functions and defines none, and this test binary links.
#[test]
fn the_driver_is_found_by_name_and_the_device_says_what_it_gives() {
    let mut d = device();
    let info = d.vmm_info().unwrap();
    assert_eq!(info, SpkVmmInfo { supported: 1, slabs: 0, chunk_bytes: CHUNK, reserved_bytes: 0, committed_bytes: 0 });
    assert_eq!((vmm_version_asked(), vmm_live().contexts), (12000, 1));
    let base = range(&mut d, 4, 1);
    d.commit(base, 0, CHUNK + 1).unwrap();
    assert_eq!(d.vmm_info().unwrap(), SpkVmmInfo { supported: 1, slabs: 1, chunk_bytes: CHUNK, reserved_bytes: 5 * CHUNK, committed_bytes: 2 * CHUNK });
    sound();
    drop(d);
    assert_eq!((vmm_live(), live_objects()), (Live::default(), 0), "the context that was retained is released, and all memory with it");
}

#[test]
fn a_range_is_addresses_until_memory_is_asked_for_and_that_comes_zeroed() {
    let mut d = device();
    let base = range(&mut d, 8, 0);
    assert_eq!(vmm_calls(), Calls { reserved: 1, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 1, contexts: 1, ..Live::default() });
    assert!(all(&mut d, base, 8 * CHUNK, UNMAPPED));
    // Three chunks for a range that touches three: each made, mapped and opened, and zeroed with one call.
    d.commit(base, CHUNK - 1, CHUNK + 2).unwrap();
    assert_eq!(vmm_calls(), Calls { created: 3, mapped: 3, accessible: 3, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 3, mappings: 3, bytes: 3 * CHUNK, contexts: 1 });
    assert!(all(&mut d, base, 3 * CHUNK, 0) && all(&mut d, base + 3 * CHUNK, 5 * CHUNK, UNMAPPED));
    d.write(base + 100, &[0x5A; 4096]).unwrap();
    assert_eq!(bytes(&mut d, base + 100, 4096), [0x5A; 4096]);
    // What is there is not asked for again, and stays what it is.
    for (offset, len) in [(0, 3 * CHUNK), (CHUNK, 1), (3 * CHUNK - 1, 1), (0, 0)] {
        d.commit(base, offset, len).unwrap();
    }
    assert_eq!(vmm_calls(), Calls::default());
    assert_eq!(bytes(&mut d, base + 100, 4096), [0x5A; 4096]);
    // A write where there is no memory is a fault, on this device as on a real one.
    assert!(d.write(base + 3 * CHUNK, &[1]).is_err());
    assert_eq!(device_faults(), 1);
    sound();
}

/// The range begins in a chunk: that chunk keeps its memory and its bytes. One that begins on a chunk takes it.
#[test]
fn giving_back_from_a_byte_on_keeps_the_chunk_the_byte_is_in() {
    let mut d = device();
    let bytes_of = 5 * CHUNK + 4096;
    let base = range(&mut d, 5, 4096);
    let fill = |d: &mut Device| {
        d.commit(base, 0, bytes_of).unwrap();
        d.write(base, &vec![0x77; bytes_of as usize]).unwrap();
        vmm_calls();
    };
    fill(&mut d);
    d.decommit(base, CHUNK + CHUNK / 2, bytes_of - CHUNK - CHUNK / 2).unwrap();
    assert_eq!(vmm_calls(), Calls { unmapped: 4, released: 4, ..Calls::default() });
    assert!(all(&mut d, base, 2 * CHUNK, 0x77), "the chunk the range begins in is whole, behind the byte as before it");
    assert!(all(&mut d, base + 2 * CHUNK, bytes_of - 2 * CHUNK, UNMAPPED));
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 2, mappings: 2, bytes: 2 * CHUNK, contexts: 1 });
    // And what comes back is zeros, not what was there.
    d.commit(base, 0, bytes_of).unwrap();
    assert!(all(&mut d, base, 2 * CHUNK, 0x77) && all(&mut d, base + 2 * CHUNK, bytes_of - 2 * CHUNK, 0));
    // From a chunk's first byte: the chunk goes. A range that ends before the end leaves the chunk it ends in.
    fill(&mut d);
    d.decommit(base, 2 * CHUNK, 2 * CHUNK + 5).unwrap();
    assert_eq!(vmm_calls(), Calls { unmapped: 2, released: 2, ..Calls::default() });
    assert!(all(&mut d, base, 2 * CHUNK, 0x77) && all(&mut d, base + 2 * CHUNK, 2 * CHUNK, UNMAPPED) && all(&mut d, base + 4 * CHUNK, CHUNK + 4096, 0x77));
    // The memory at the front is no longer all there is: a commit behind the gap looks at the chunks.
    d.commit(base, 4 * CHUNK, CHUNK).unwrap();
    assert_eq!(vmm_calls(), Calls::default());
    d.commit(base, 0, bytes_of).unwrap();
    assert_eq!(vmm_calls(), Calls { created: 2, mapped: 2, accessible: 2, ..Calls::default() });
    // Nothing whole in the range: nothing goes.
    d.decommit(base, 1, 2 * CHUNK - 2).unwrap();
    d.decommit(base, 5 * CHUNK + 1, 100).unwrap();
    assert_eq!(vmm_calls(), Calls::default());
    // All of it, and the addresses are still the range's.
    d.decommit(base, 0, bytes_of).unwrap();
    assert_eq!(vmm_live(), Live { ranges: 1, contexts: 1, ..Live::default() });
    assert!(all(&mut d, base, bytes_of, UNMAPPED));
    d.commit(base, bytes_of - 1, 1).unwrap();
    assert!(all(&mut d, base + 5 * CHUNK, 4096, 0));
    sound();
}

/// Whichever call of the driver fails, and at whichever chunk: what the commit had made by then is unmapped and
/// released, the range and its neighbour are as they were, and the caller hears that there was no memory.
#[test]
fn a_commit_that_fails_takes_back_what_it_made() {
    for (call, at) in [(CREATE, 1), (CREATE, 3), (CREATE, 5), (MAP, 1), (MAP, 4), (ACCESS, 2), (ACCESS, 5)] {
        let mut d = device();
        let [a, b] = [0, 1].map(|_| range(&mut d, 8, 0));
        d.commit(a, 0, 2 * CHUNK).unwrap();
        d.commit(b, 0, CHUNK).unwrap();
        d.write(a, &vec![0xAA; 2 * CHUNK as usize]).unwrap();
        d.write(b, &vec![0xBB; CHUNK as usize]).unwrap();
        let before = (vmm_live(), vmm_calls()).0;
        vmm_fail_in(call, at);
        assert_eq!(d.commit(b, CHUNK, 5 * CHUNK), Err(BackendError::OutOfMemory(5 * CHUNK)), "call {call} at {at}");
        let calls = vmm_calls();
        assert_eq!((calls.created, calls.mapped, calls.wrong), (calls.released, calls.unmapped, 0), "call {call} at {at}: {calls:?}");
        assert_eq!(vmm_live(), before, "call {call} at {at}");
        assert!(all(&mut d, a, 2 * CHUNK, 0xAA) && all(&mut d, b, CHUNK, 0xBB) && all(&mut d, b + CHUNK, 7 * CHUNK, UNMAPPED), "call {call} at {at}");
        // The same call again, with a driver that does what it is asked.
        d.commit(b, CHUNK, 5 * CHUNK).unwrap();
        assert!(all(&mut d, b, CHUNK, 0xBB) && all(&mut d, b + CHUNK, 5 * CHUNK, 0));
        assert_eq!(d.vmm_info().unwrap().committed_bytes, 8 * CHUNK);
        sound();
    }
}

#[test]
fn a_device_without_memory_refuses_the_range_and_keeps_the_rest() {
    let mut d = device();
    let [a, b] = [0, 1].map(|_| range(&mut d, 8, 0));
    vmm_budget(6 * CHUNK);
    d.commit(a, 0, 4 * CHUNK).unwrap();
    d.write(a, &vec![0xAA; 4 * CHUNK as usize]).unwrap();
    vmm_calls();
    // Three chunks, and room for two.
    assert_eq!(d.commit(b, 0, 3 * CHUNK), Err(BackendError::OutOfMemory(3 * CHUNK)));
    assert_eq!(vmm_calls(), Calls { created: 2, mapped: 2, accessible: 2, unmapped: 2, released: 2, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 2, handles: 4, mappings: 4, bytes: 4 * CHUNK, contexts: 1 });
    assert!(all(&mut d, a, 4 * CHUNK, 0xAA) && all(&mut d, b, 8 * CHUNK, UNMAPPED));
    // What fits is given. Memory that another range gives back is there for this one.
    d.commit(b, 0, 2 * CHUNK).unwrap();
    assert_eq!(d.commit(a, 4 * CHUNK, 1), Err(BackendError::OutOfMemory(1)));
    d.decommit(a, 2 * CHUNK, 6 * CHUNK).unwrap();
    d.commit(b, 2 * CHUNK, 2 * CHUNK).unwrap();
    assert!(all(&mut d, a, 2 * CHUNK, 0xAA) && all(&mut d, b, 4 * CHUNK, 0));
    sound();
}

/// A limit is a device with that much memory: the same refusal, by the same way back.
#[test]
fn a_limit_refuses_as_a_device_without_memory_does() {
    let mut d = device();
    let [a, b] = [0, 1].map(|_| range(&mut d, 8, 0));
    d.vmm_limit(5 * CHUNK + 1).unwrap();
    d.commit(a, 0, 3 * CHUNK).unwrap();
    d.write(a, &vec![0xAA; 3 * CHUNK as usize]).unwrap();
    vmm_calls();
    assert_eq!(d.commit(b, 0, 3 * CHUNK), Err(BackendError::OutOfMemory(3 * CHUNK)));
    assert_eq!(vmm_calls(), Calls { created: 2, mapped: 2, accessible: 2, unmapped: 2, released: 2, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 2, handles: 3, mappings: 3, bytes: 3 * CHUNK, contexts: 1 });
    assert!(all(&mut d, a, 3 * CHUNK, 0xAA) && all(&mut d, b, 8 * CHUNK, UNMAPPED));
    d.commit(b, 0, 2 * CHUNK).unwrap();
    // What another range gives back counts, and so does a limit that is raised or taken away.
    d.decommit(a, CHUNK, 7 * CHUNK).unwrap();
    d.commit(b, 2 * CHUNK, 2 * CHUNK).unwrap();
    assert_eq!(d.commit(b, 4 * CHUNK, 1), Err(BackendError::OutOfMemory(1)));
    d.vmm_limit(0).unwrap();
    d.commit(b, 4 * CHUNK, 4 * CHUNK).unwrap();
    // A limit below what is held takes nothing away.
    d.vmm_limit(CHUNK).unwrap();
    assert_eq!(d.vmm_info().unwrap().committed_bytes, 9 * CHUNK);
    assert!(all(&mut d, a, CHUNK, 0xAA) && all(&mut d, b, 8 * CHUNK, 0));
    sound();
}

/// The stream refuses to zero. That is no lack of memory, and the chunks go back all the same.
#[test]
fn a_zeroing_that_fails_is_a_device_error_and_leaves_nothing() {
    let mut d = device();
    let base = range(&mut d, 4, 0);
    fail_next_memset();
    let failed = d.commit(base, 0, 2 * CHUNK);
    assert!(matches!(&failed, Err(BackendError::Device(why)) if why.contains("cudaMemsetAsync")), "{failed:?}");
    assert_eq!(vmm_calls(), Calls { reserved: 1, created: 2, mapped: 2, accessible: 2, unmapped: 2, released: 2, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 1, contexts: 1, ..Live::default() });
    d.commit(base, 0, 2 * CHUNK).unwrap();
    assert!(all(&mut d, base, 2 * CHUNK, 0));
    // Zeroing by itself touches what has memory and nothing else.
    d.write(base, &vec![0x33; 2 * CHUNK as usize]).unwrap();
    d.zero(base, CHUNK + 10, 3 * CHUNK - 10).unwrap();
    assert!(all(&mut d, base, CHUNK + 10, 0x33) && all(&mut d, base + CHUNK + 10, CHUNK - 10, 0) && all(&mut d, base + 2 * CHUNK, 2 * CHUNK, UNMAPPED));
    sound();
}

/// A range goes whole with `free`, and with the device what nobody freed.
#[test]
fn a_range_and_its_memory_go_with_free_or_with_the_device() {
    let mut d = device();
    let [a, b] = [0, 1].map(|_| range(&mut d, 4, 0));
    d.commit(a, 0, 3 * CHUNK).unwrap();
    d.commit(b, CHUNK, 2 * CHUNK).unwrap();
    d.write(b + CHUNK, &[0xB0; 64]).unwrap();
    vmm_calls();
    d.unreserve(a);
    assert_eq!(vmm_calls(), Calls { unmapped: 3, released: 3, freed: 1, ..Calls::default() });
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 2, mappings: 2, bytes: 2 * CHUNK, contexts: 1 });
    assert_eq!(bytes(&mut d, b + CHUNK, 64), [0xB0; 64]);
    // Freed once.
    d.unreserve(a);
    assert_eq!(vmm_calls(), Calls::default());
    // A range the driver would not unmap is still held, and goes with the device.
    vmm_fail_in(UNMAP, 2);
    d.unreserve(b);
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 1, mappings: 1, bytes: CHUNK, contexts: 1 });
    assert_eq!(d.vmm_info().unwrap().slabs, 1);
    sound();
    drop(d);
    assert_eq!((vmm_live(), vmm_calls().wrong, live_objects()), (Live::default(), 0, 0));
}

/// Every other failure of the driver on the way out: the caller hears of it, and nothing is held twice or lost.
#[test]
fn what_the_driver_refuses_to_take_back_is_reported() {
    let mut d = device();
    let base = range(&mut d, 4, 0);
    d.commit(base, 0, 4 * CHUNK).unwrap();
    vmm_fail_in(UNMAP, 1);
    let failed = d.decommit(base, 2 * CHUNK, 2 * CHUNK);
    assert!(matches!(&failed, Err(BackendError::Device(why)) if why.contains("cuMemUnmap")), "{failed:?}");
    // The chunk that would not go is mapped and in the books; the other one went.
    assert_eq!(d.vmm_info().unwrap().committed_bytes, 3 * CHUNK);
    assert_eq!(vmm_live().mappings, 3);
    d.decommit(base, 2 * CHUNK, 2 * CHUNK).unwrap();
    assert_eq!((d.vmm_info().unwrap().committed_bytes, vmm_live().handles), (2 * CHUNK, 2));
    // Unmapped, and its memory would not go. The chunk takes that memory again, zeroed like any other.
    d.write(base + CHUNK, &[0x66; 64]).unwrap();
    vmm_fail_in(RELEASE, 1);
    let failed = d.decommit(base, CHUNK, CHUNK);
    assert!(matches!(&failed, Err(BackendError::Device(why)) if why.contains("cuMemRelease")), "{failed:?}");
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 2, mappings: 1, bytes: 2 * CHUNK, contexts: 1 });
    vmm_calls();
    d.commit(base, CHUNK, CHUNK).unwrap();
    assert_eq!(vmm_calls(), Calls { mapped: 1, accessible: 1, ..Calls::default() });
    assert!(all(&mut d, base + CHUNK, CHUNK, 0));
    // The range goes when the driver lets all of it go, and no sooner.
    for call in [RELEASE, FREE] {
        vmm_fail_in(call, 1);
        d.unreserve(base);
        assert_eq!(vmm_live().ranges, 1, "call {call}");
    }
    d.unreserve(base);
    assert_eq!(vmm_live(), Live { contexts: 1, ..Live::default() });
    sound();
}

/// No addresses to be had: the memory is allocated whole, as for a device that knows nothing of this.
#[test]
fn where_memory_cannot_come_on_demand_it_is_allocated_whole_and_zeroed() {
    // Less than a chunk, on a device that could.
    let mut d = device();
    let (small, chunk) = d.reserve(CHUNK - 1).unwrap();
    assert_eq!((chunk, vmm_calls(), vmm_live().ranges), (0, Calls::default(), 0));
    assert!(all(&mut d, small, CHUNK - 1, 0));
    d.write(small, &[5; 32]).unwrap();
    d.commit(small, 0, CHUNK - 1).unwrap();
    d.decommit(small, 0, CHUNK - 1).unwrap();
    assert_eq!(bytes(&mut d, small, 32), [5; 32]);
    d.zero(small, 8, 24).unwrap();
    assert_eq!(bytes(&mut d, small, 32), [&[5u8; 8][..], &[0; 24]].concat());
    // The driver has no addresses left.
    vmm_fail_in(RESERVE, 1);
    let (whole, chunk) = d.reserve(4 * CHUNK).unwrap();
    assert_eq!((chunk, vmm_live().ranges), (0, 0));
    assert!(all(&mut d, whole, 4 * CHUNK, 0));
    // Only state.
    let mut dev = std::ptr::null_mut();
    let mut chunk = 0;
    for class in [SPK_MEM_SCRATCH, SPK_MEM_CONTROL, SPK_MEM_STAGING] {
        // SAFETY: valid out pointers on the live test runtime.
        assert_eq!(unsafe { ffi::spk_rt_alloc_demand(d.rt, 4 * CHUNK, class, &mut dev, &mut chunk) }, SPK_E_INVALID);
    }
    sound();
    drop(d);
    assert_eq!(live_objects(), 0);
}

#[test]
fn a_device_or_a_driver_that_cannot_says_so_and_allocates() {
    // The device does not map memory to reserved addresses.
    {
        vmm_absent();
        let mut d = device();
        let why = d.vmm_info().unwrap_err();
        assert!(matches!(&why, BackendError::Unsupported(why) if why.contains("does not map memory")), "{why:?}");
        let (base, chunk) = d.reserve(4 * CHUNK).unwrap();
        assert_eq!((chunk, vmm_live(), vmm_calls()), (0, Live::default(), Calls::default()));
        assert!(all(&mut d, base, 4 * CHUNK, 0));
        d.commit(base, 0, 4 * CHUNK).unwrap();
        d.decommit(base, 0, 4 * CHUNK).unwrap();
    }
    assert_eq!(live_objects(), 0);
}

/// Each of the twelve entry points that giving memory takes is in turn one the driver does not have.
#[test]
fn a_driver_without_one_of_the_entry_points_is_not_used_at_all() {
    let names = [
        "cuDeviceGet",
        "cuDeviceGetAttribute",
        "cuDevicePrimaryCtxRetain",
        "cuCtxSetCurrent",
        "cuMemGetAllocationGranularity",
        "cuMemAddressReserve",
        "cuMemAddressFree",
        "cuMemCreate",
        "cuMemRelease",
        "cuMemMap",
        "cuMemUnmap",
        "cuMemSetAccess",
    ];
    for (i, name) in names.iter().enumerate() {
        let mut d = device();
        vmm_hide_entry_in(i as i32 + 1);
        let why = d.vmm_info().unwrap_err();
        assert!(matches!(&why, BackendError::Unsupported(why) if why.ends_with(&format!("no entry point {name}"))), "{name}: {why:?}");
        let (base, chunk) = d.reserve(4 * CHUNK).unwrap();
        assert_eq!((chunk, vmm_live(), vmm_calls()), (0, Live::default(), Calls::default()), "{name}");
        assert!(all(&mut d, base, CHUNK, 0));
        drop(d);
        assert_eq!(live_objects(), 0, "{name}");
    }
}

/// The thirteenth gives the context back at the end, and a driver knows it by the name of the API: the header
/// renames the symbol (`_v2`), and a GB10's driver has no entry point of that name. Without it under either
/// name memory comes on demand all the same, and the context stays the process's.
#[test]
fn the_context_is_given_back_by_the_name_of_the_api_and_kept_where_the_driver_has_no_such_entry() {
    {
        let mut d = device();
        d.vmm_info().unwrap();
        assert_eq!((vmm_live().contexts, vmm_calls().wrong), (1, 0), "no name was asked for that the driver does not have");
        drop(d);
        assert_eq!(vmm_live().contexts, 0);
    }
    vmm_no_release();
    let mut d = device();
    assert_eq!(d.vmm_info().unwrap().supported, 1);
    let base = range(&mut d, 4, 0);
    d.commit(base, 0, 2 * CHUNK).unwrap();
    assert!(all(&mut d, base, 2 * CHUNK, 0));
    drop(d);
    assert_eq!((vmm_live(), live_objects()), (Live { contexts: 1, ..Live::default() }, 1), "everything but the context went");
}

/// A capture records what the stream is given, and a wait would end it: memory neither comes nor goes inside one.
/// A range that is all there is no work, and may be asked for.
#[test]
fn memory_neither_comes_nor_goes_during_a_capture_or_a_fork() {
    let mut d = device();
    let base = range(&mut d, 4, 0);
    d.commit(base, 0, CHUNK).unwrap();
    d.commit(base, 2 * CHUNK, CHUNK).unwrap();
    vmm_calls();
    d.begin_graph().unwrap();
    assert_eq!((d.commit(base, 0, CHUNK), d.commit(base, 2 * CHUNK + 1, 100)), (Ok(()), Ok(())));
    assert!(matches!(d.commit(base, 0, 2 * CHUNK), Err(BackendError::Capture(_))));
    assert!(matches!(d.decommit(base, 0, CHUNK), Err(BackendError::Capture(_))));
    assert!(matches!(d.zero(base, 0, CHUNK), Err(BackendError::Capture(_))));
    assert!(matches!(d.reserve(4 * CHUNK), Err(BackendError::Capture(_))));
    d.abort_graph();
    d.fork().unwrap();
    assert_eq!(d.commit(base, 0, CHUNK), Ok(()));
    assert!(matches!(d.commit(base, 0, 2 * CHUNK), Err(BackendError::Invalid(_))));
    d.join().unwrap();
    assert_eq!(vmm_calls(), Calls::default());
    assert_eq!(vmm_live(), Live { ranges: 1, handles: 2, mappings: 2, bytes: 2 * CHUNK, contexts: 1 });
    d.commit(base, 0, 4 * CHUNK).unwrap();
    sound();
}

/// The memory of a range goes once both lanes are done with it.
#[test]
fn memory_goes_when_both_lanes_have_been_waited_for() {
    let mut d = device();
    let base = range(&mut d, 2, 0);
    d.commit(base, 0, 2 * CHUNK).unwrap();
    let args = SpkResidNormArgs::default();
    let kernel = KernelCall::ResidNorm(&args);
    side(&mut d);
    d.launch(&kernel).unwrap();
    d.join().unwrap();
    d.launch(&kernel).unwrap();
    given();
    d.decommit(base, 0, 2 * CHUNK).unwrap();
    let waited = given();
    assert!(waited.contains(&(OP_SYNC, 1)) && waited.contains(&(OP_SYNC, 2)), "{waited:?}");
    assert_eq!(vmm_live(), Live { ranges: 1, contexts: 1, ..Live::default() });
    sound();
}

/// A graph holds the addresses of a range from before it had memory, and from before it lost and found it again.
#[test]
fn a_range_keeps_its_addresses_through_all_of_it() {
    let mut d = device();
    let base = range(&mut d, 4, 0);
    d.begin_graph().unwrap();
    d.launch(&KernelCall::ResidNorm(&SpkResidNormArgs::default())).unwrap();
    let graph = d.end_graph().unwrap();
    for _ in 0..3 {
        d.commit(base, 0, 4 * CHUNK).unwrap();
        d.write(base + 3 * CHUNK, &[0xC4; 16]).unwrap();
        d.run_graph(graph).unwrap();
        assert_eq!(bytes(&mut d, base + 3 * CHUNK, 16), [0xC4; 16]);
        d.decommit(base, 0, 4 * CHUNK).unwrap();
    }
    assert_eq!(vmm_calls(), Calls { reserved: 1, created: 12, mapped: 12, accessible: 12, unmapped: 12, released: 12, ..Calls::default() });
    sound();
}

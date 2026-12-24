//! What Device and rt.cpp allocate and adopt goes back once, by the call of its kind, and at the latest with the device:
//! the context, and what is left in it, stays until the process ends.
use super::*;

/// Device memory, pinned memory and registrations: `memory::Calls` in `memory.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Calls {
    made: [i32; 3],
    gone: [i32; 3],
    wrong: i32,
}

unsafe extern "C" {
    safe fn count_memory();
    safe fn run_out_of_memory();
    safe fn fail_next_free();
    safe fn memory_calls() -> Calls;
}

const CLASSES: [MemClass; 4] = [MemClass::State, MemClass::Scratch, MemClass::Control, MemClass::Staging];

/// A device whose memory is counted, and what it allocated for itself.
fn counted(host_visible: bool) -> (Device, Calls) {
    count_memory();
    let mut d = Device::create().unwrap();
    d.host_visible = host_visible;
    (d, memory_calls())
}

/// What the calls since the last look gave back, where nothing else was to happen.
fn gone() -> [i32; 3] {
    let calls = memory_calls();
    assert_eq!(calls, Calls { gone: calls.gone, ..Calls::default() });
    calls.gone
}

/// Nobody frees the buffers of an engine one by one. An allocation of no bytes is one too: rt.cpp makes it a byte.
#[test]
fn what_is_left_goes_with_the_device() {
    for (host_visible, made) in [(false, [6, 2, 0]), (true, [0, 8, 0])] {
        let (mut d, own) = counted(host_visible);
        for class in CLASSES {
            d.alloc(64, class).unwrap();
            d.alloc(0, class).unwrap();
        }
        assert_eq!(memory_calls(), Calls { made, ..Calls::default() });
        drop(d);
        assert_eq!(gone(), [own.made[0] + made[0], made[1], 0], "host-visible {host_visible}");
    }
}

/// The capture ends and both lanes are waited for before any memory goes, also when emission is interrupted.
#[test]
fn memory_goes_when_the_streams_are_done() {
    let (mut d, own) = counted(false);
    for class in CLASSES {
        d.alloc(64, class).unwrap();
    }
    let args = SpkResidNormArgs::default();
    let kernel = KernelCall::ResidNorm(&args);
    d.launch(&kernel).unwrap();
    d.begin_graph().unwrap();
    side(&mut d);
    d.launch(&kernel).unwrap();
    memory_calls();
    drop(d);
    assert_eq!(gone(), [own.made[0] + 3, 1, 0]);
    // SAFETY: null asks only about thread-local stub state after destruction.
    assert!(unsafe { clean_runtime(std::ptr::null()) });
}

#[test]
fn a_buffer_is_freed_once() {
    for host_visible in [false, true] {
        let (mut d, own) = counted(host_visible);
        for class in CLASSES {
            let [buf, other] = [64, 64].map(|bytes| d.alloc(bytes, class).unwrap());
            let pinned = host_visible || class == MemClass::Staging;
            memory_calls();
            d.free(buf);
            assert_eq!(gone(), [!pinned as i32, pinned as i32, 0], "{class:?}");
            assert_eq!([buf, other].map(|b| d.host_range(b.dev, 64).is_some()), [false, pinned], "{class:?}");
            d.free(buf);
            assert_eq!(gone(), [0; 3], "{class:?}");
        }
        drop(d);
        let others = if host_visible { [0, 4] } else { [3, 1] };
        assert_eq!(gone(), [own.made[0] + others[0], others[1], 0]);
    }
}

/// Memory that would not go is still there, for the host to reach too, and the drop tries again.
#[test]
fn a_failed_free_is_not_forgotten() {
    let (mut d, own) = counted(false);
    for class in CLASSES {
        let buf = d.alloc(64, class).unwrap();
        memory_calls();
        fail_next_free();
        d.free(buf);
        assert_eq!(gone(), [0; 3], "{class:?}");
        assert_eq!(d.host_range(buf.dev, 64).is_some(), class == MemClass::Staging);
    }
    drop(d);
    assert_eq!(gone(), [own.made[0] + 3, 1, 0]);
}

/// Adopted memory is its owner's: the device takes its registration back and never frees it.
#[test]
fn adopted_memory_is_unregistered_and_not_freed() {
    let (mut d, own) = counted(false);
    let host = [[7u8; 64]; 2];
    let [released, left] = [0, 1].map(|i| HostRegion { addr: host[i].as_ptr() as u64, bytes: 64 });
    assert_eq!([released, left].map(|r| d.adopt(r, true).unwrap()), [released.addr, left.addr]);
    assert_eq!(memory_calls().made, [0, 0, 2]);
    for class in CLASSES {
        d.free(Buf { dev: left.addr, bytes: 64, class });
    }
    assert_eq!(gone(), [0; 3]);
    d.release(released).unwrap();
    assert_eq!(gone(), [0, 0, 1]);
    drop(d);
    assert_eq!(gone(), [own.made[0], 0, 1]);
}

#[test]
fn an_allocation_that_does_not_fit_says_how_much_it_was() {
    let (mut d, own) = counted(false);
    for class in CLASSES {
        run_out_of_memory();
        assert_eq!(d.alloc(12_345, class), Err(BackendError::OutOfMemory(12_345)));
        d.alloc(64, class).unwrap();
    }
    assert_eq!(memory_calls().made, [3, 1, 0]);
    drop(d);
    assert_eq!(gone(), [own.made[0] + 3, 1, 0]);
}

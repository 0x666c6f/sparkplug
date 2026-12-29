//! Exercise the real Device and rt.cpp with host stubs in place of CUDA.
use super::*;

mod lanes;
mod memory;
mod vmm;

#[cfg(capture_stub_failed)]
compile_error!("CPU capture tests require the host C++17 shim. See the build script warning.");

#[link(name = "capture_test", kind = "static")]
#[cfg_attr(target_vendor = "apple", link(name = "c++"))]
#[cfg_attr(not(target_vendor = "apple"), link(name = "stdc++"))]
unsafe extern "C" {
    safe fn fail_next_begin();
    safe fn fail_next_end();
    safe fn fail_next_instantiate();
    safe fn fail_next_wait();
    safe fn fail_next_graph();
    safe fn fail_next_sync();
    safe fn fail_malloc_in(calls: i32);
    safe fn capture_ends() -> i32;
    safe fn live_handles() -> i32;
    safe fn live_objects() -> i32;
    fn trace_kernels(rt: *mut SpkRt);
    fn clean_runtime(rt: *const SpkRt) -> bool;
    fn on_side(rt: *const SpkRt) -> bool;
    fn watch_drop(rt: *const SpkRt);
}

fn side(d: &mut Device) {
    d.fork().unwrap();
    d.lane(true).unwrap();
    // SAFETY: the device owns the live test runtime.
    assert!(unsafe { on_side(d.rt) });
}

fn eager(d: &mut Device) {
    // Check before the first eager launch, with no intervening begin or lane selection.
    // SAFETY: the device owns the live test runtime.
    assert!(unsafe { clean_runtime(d.rt) });
    assert!(d.capture.is_none());
    assert!(d.lane(true).is_err());
    assert!(d.join().is_err());
    side(d);
    assert!(d.fork().is_err());
    d.join().unwrap();
    // SAFETY: the device owns the live test runtime.
    assert!(unsafe { clean_runtime(d.rt) });
}

thread_local! {
    /// What the process holds, reading by reading, the last one first; then nobody knows.
    static HELD: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(vec![]) };
}

/// The host memory of the graphs is what the process grew by from the beginning of each capture to its end, and nothing
/// of what it took before, between or behind them, or in a capture that came to nothing.
#[test]
fn the_memory_of_the_graphs_is_what_their_captures_took() {
    let mut d = Device::create().unwrap();
    d.anonymous = || HELD.with_borrow_mut(Vec::pop);
    let holds = |readings: &[u64]| HELD.with_borrow_mut(|h| *h = readings.iter().rev().copied().collect());
    let left = || HELD.with_borrow(Vec::len);
    let capture = |d: &mut Device, calls: u32| {
        d.begin_graph().unwrap();
        (0..calls).for_each(|_| d.captured_call().unwrap());
        d.end_graph()
    };
    assert_eq!(d.graph_host_bytes(), 0);
    // The second one is cut into two parts, which are one graph.
    holds(&[1_000, 8_000, 50_000, 56_000]);
    assert_eq!((capture(&mut d, 1).unwrap(), d.graph_host_bytes()), (GraphId(0), 7_000));
    assert_eq!((capture(&mut d, HEAD_PART_CALLS + 1).unwrap(), d.graph_host_bytes()), (GraphId(1), 13_000));
    assert_eq!(left(), 0, "two readings for each");
    // A replay takes nothing, and nobody looks.
    holds(&[90_000]);
    d.run_graph(GraphId(0)).unwrap();
    assert_eq!((left(), d.graph_host_bytes()), (1, 13_000));
    // One that fails, and one that is given up.
    holds(&[60_000, 70_000]);
    fail_next_end();
    assert!(capture(&mut d, 1).is_err());
    d.begin_graph().unwrap();
    d.abort_graph();
    assert_eq!((left(), d.graph_host_bytes()), (0, 13_000));
    // Another thread gave back more than the graph took, or the system does not say what the process holds.
    holds(&[80_000, 75_000]);
    capture(&mut d, 1).unwrap();
    capture(&mut d, 1).unwrap();
    holds(&[80_000]);
    capture(&mut d, 1).unwrap();
    assert_eq!((d.graphs.len(), d.graph_host_bytes()), (5, 13_000));
}

/// On Linux the figures are there.
#[test]
#[cfg(target_os = "linux")]
fn the_process_knows_what_it_holds() {
    let d = Device::create().unwrap();
    let before = (d.anonymous)().unwrap();
    let block = std::hint::black_box(vec![1u8; 256 << 20]);
    let grown = (d.anonymous)().unwrap().saturating_sub(before);
    assert!((200 << 20..).contains(&grown), "{grown} bytes for a block of {}", block.len());
}

#[test]
fn failed_end_mid_fork_allows_immediate_eager_work_and_recapture() {
    let mut d = Device::create().unwrap();
    for invalidated in [true, false] {
        d.begin_graph().unwrap();
        side(&mut d);
        if invalidated {
            fail_next_end();
        }
        assert!(matches!(d.end_graph(), Err(BackendError::Capture(_))));
        assert_eq!(live_handles(), 0);
        eager(&mut d);
    }
    d.begin_graph().unwrap();
    side(&mut d);
    d.join().unwrap();
    let graph = d.end_graph().unwrap();
    assert_eq!(graph, GraphId(0));
    d.run_graph(graph).unwrap();
    eager(&mut d);
    drop(d);
    assert_eq!(live_handles(), 0);
}

#[test]
fn failed_join_clears_the_pending_cuda_error_on_abort() {
    let mut d = Device::create().unwrap();
    d.begin_graph().unwrap();
    side(&mut d);
    fail_next_wait();
    assert!(d.join().is_err());
    d.abort_graph();
    eager(&mut d);
    assert_eq!(live_handles(), 0);
}

#[test]
fn a_split_waits_for_join_and_an_unmatched_end_preserves_an_eager_fork() {
    let mut d = Device::create().unwrap();
    side(&mut d);
    assert!(d.begin_graph().is_err());
    assert!(d.end_graph().is_err());
    d.join().unwrap();

    d.begin_graph().unwrap();
    side(&mut d);
    for _ in 0..HEAD_PART_CALLS {
        d.captured_call().unwrap();
    }
    assert_eq!(live_handles(), 0);
    d.join().unwrap();
    d.captured_call().unwrap();
    let graph = d.end_graph().unwrap();
    assert_eq!(live_handles(), 4);
    d.run_graph(graph).unwrap();
    eager(&mut d);
    drop(d);
    assert_eq!(live_handles(), 0);
}

#[test]
fn abort_releases_the_completed_head_and_resets_the_side_lane() {
    let mut d = Device::create().unwrap();
    d.begin_graph().unwrap();
    for _ in 0..HEAD_PART_CALLS {
        d.captured_call().unwrap();
    }
    assert_eq!(live_handles(), 2);
    side(&mut d);
    d.abort_graph();
    assert_eq!(live_handles(), 0);
    eager(&mut d);
}

#[test]
fn failed_split_does_not_end_twice_or_leak_the_head() {
    let mut d = Device::create().unwrap();
    for fail in [fail_next_begin, fail_next_end, fail_next_instantiate] {
        let before = capture_ends();
        d.begin_graph().unwrap();
        fail();
        assert!((0..HEAD_PART_CALLS).try_for_each(|_| d.captured_call()).is_err());
        d.abort_graph();
        assert_eq!(capture_ends(), before + 1);
        assert_eq!(live_handles(), 0);
        eager(&mut d);
    }
}

#[test]
fn drop_ends_capture_before_sync_even_during_unwind() {
    let before = capture_ends();
    let result = std::panic::catch_unwind(|| {
        let mut d = Device::create().unwrap();
        d.begin_graph().unwrap();
        for _ in 0..HEAD_PART_CALLS {
            d.captured_call().unwrap();
        }
        side(&mut d);
        fail_next_end();
        // SAFETY: the stub observes the runtime during its first sync, before deletion.
        unsafe { watch_drop(d.rt) };
        panic!("interrupted emission");
    });
    assert!(result.is_err());
    assert_eq!(capture_ends(), before + 2);
    // SAFETY: null asks only about thread-local stub state after destruction.
    assert!(unsafe { clean_runtime(std::ptr::null()) });
    assert_eq!(live_handles(), 0);
}

fn kernel(d: &mut Device) -> Result<(), BackendError> {
    d.launch(&KernelCall::ResidNorm(&SpkResidNormArgs::default()))
}

/// CUDA keeps the error of a failed call until somebody asks for it, and the next to ask is the check behind the
/// next kernel. After a graph that could not be launched that is the first kernel of the eager step in its place.
#[test]
fn the_error_of_a_failed_call_is_not_the_next_kernels() {
    let mut d = Device::create().unwrap();
    d.begin_graph().unwrap();
    kernel(&mut d).unwrap();
    let graph = d.end_graph().unwrap();
    type Call = fn(&mut Device, GraphId) -> Result<(), BackendError>;
    let calls: [(&str, Call); 4] = [
        ("a graph", |d, g| {
            fail_next_graph();
            d.run_graph(g)
        }),
        ("a sync", |d, _| {
            fail_next_sync();
            d.sync()
        }),
        // The stub refuses both.
        ("an unregistration", |d, _| d.release(HostRegion { addr: 0x1000, bytes: 64 })),
        ("pinned memory", |d, _| d.alloc(64, MemClass::Staging).map(drop)),
    ];
    for (what, fails) in calls {
        assert!(matches!(fails(&mut d, graph), Err(BackendError::Device(why)) if why.ends_with("injected error")), "{what}");
        kernel(&mut d).unwrap_or_else(|e| panic!("the kernel after {what}: {e}"));
    }
}

/// With `SPARKPLUG_KERNEL_TRACE` every launch is waited for, and a fault belongs to the kernel that was.
#[test]
fn a_traced_fault_has_the_name_of_its_kernel() {
    let mut d = Device::create().unwrap();
    // SAFETY: the device owns the live test runtime.
    unsafe { trace_kernels(d.rt) };
    kernel(&mut d).unwrap();
    fail_next_sync();
    let Err(BackendError::Device(why)) = kernel(&mut d) else { panic!("the fault was not reported") };
    assert!(why.contains("resid_norm: injected error"), "{why}");
    kernel(&mut d).unwrap();
}

/// The five allocations of a runtime fail one after the other: each time all that was made is given back, no error
/// stays behind for the kernels of another runtime, and out of memory is called that.
#[test]
fn a_runtime_that_cannot_be_made_leaves_nothing_behind() {
    let mut d = Device::create().unwrap();
    let objects = live_objects();
    for nth in 1..=5 {
        fail_malloc_in(nth);
        assert!(matches!(Device::create(), Err(BackendError::OutOfMemory(_))), "allocation {nth}");
        assert_eq!(live_objects(), objects, "allocation {nth}");
        kernel(&mut d).unwrap_or_else(|e| panic!("allocation {nth}: {e}"));
    }
    drop(d);
    assert_eq!(live_objects(), 0);
}

/// To destroy a graph or a runtime returns nothing. If the wait before it fails, no kernel is blamed for that.
#[test]
fn the_error_of_a_destructor_is_not_the_next_kernels() {
    let (mut d, other) = (Device::create().unwrap(), Device::create().unwrap());
    d.begin_graph().unwrap();
    kernel(&mut d).unwrap();
    d.end_graph().unwrap();
    let parts = d.graphs.pop().unwrap();
    fail_next_sync();
    d.destroy_parts(parts);
    kernel(&mut d).unwrap();
    fail_next_sync();
    drop(other);
    kernel(&mut d).unwrap();
}

#[test]
fn out_of_memory_says_how_much_was_asked_for() {
    let mut d = Device::create().unwrap();
    fail_malloc_in(1);
    assert_eq!(d.alloc(12_345, MemClass::Scratch).map(drop), Err(BackendError::OutOfMemory(12_345)));
    d.alloc(64, MemClass::Scratch).map(|buf| d.free(buf)).unwrap();
}

/// `cudaFree` has to wait for the kernels, and to wait for a stream that is captured ends the capture. So neither
/// memory nor a registration goes while one is open, as nothing is allocated then.
#[test]
fn nothing_is_freed_into_a_capture() {
    let mut d = Device::create().unwrap();
    let buf = d.alloc(64, MemClass::State).unwrap();
    d.begin_graph().unwrap();
    kernel(&mut d).unwrap();
    // SAFETY: `buf` is the live runtime's.
    assert_eq!(unsafe { ffi::spk_rt_free(d.rt, buf.dev as *mut c_void, SPK_MEM_STATE) }, SPK_E_CAPTURE);
    assert!(matches!(d.release(HostRegion { addr: 0x1000, bytes: 64 }), Err(BackendError::Capture(_))));
    let graph = d.end_graph().unwrap();
    d.run_graph(graph).unwrap();
    // SAFETY: the device owns the live test runtime.
    assert!(unsafe { clean_runtime(d.rt) });
    d.free(buf);
}

/// A region that CUDA would not unregister is tried again when the device goes: its owner is still to free it.
#[test]
fn a_region_that_stays_registered_is_not_forgotten() {
    let mut d = Device::create().unwrap();
    d.adopted.push(0x1000);
    assert!(d.release(HostRegion { addr: 0x1000, bytes: 64 }).is_err());
    assert_eq!(d.adopted, [0x1000]);
}

/// A range is the host's only if all of it lies in one allocation, also where its end is past the last address.
#[test]
fn a_host_range_lies_inside_its_allocation() {
    let mut d = Device::create().unwrap();
    d.host_of.insert(0x1000, (0x7000, 64));
    let at = |dev, len| d.host_range(dev, len).map(|p| p as u64);
    assert_eq!([at(0x1000, 64), at(0x1010, 48), at(0x1040, 0)], [Some(0x7000), Some(0x7010), Some(0x7040)]);
    for (dev, len) in [(0xFFF, 1), (0x1000, 65), (0x1010, 49), (0x1041, 0), (0x1010, u64::MAX), (0x1010, u64::MAX - 0x100F), (u64::MAX, 1), (u64::MAX - 7, 8)] {
        assert_eq!(at(dev, len), None, "{dev:#x} + {len:#x}");
    }
}

/// Entries share the full LM head exactly where that saves a read of it, and no other call with FULL is shared.
#[test]
fn entries_share_the_full_head_where_that_saves_a_read() {
    let head = SpkWeight { format: TensorFormat::Int4G32T16 as u32, n: 262_144, k: 3072, ..Default::default() };
    let mut shared = 0;
    for (n, e) in (1..=SPK_MAX_ENTRIES).flat_map(|n| (1..=8).map(move |e| (n, e))).filter(|(n, e)| n * e <= SPK_STEP_ROWS) {
        let a = SpkHeadArgs { head, x: 1 << 20, logits: 1 << 30, ctl: 1 << 12, ops: SPK_HEAD_FULL, rows: n * e, entry_rows: e, ..Default::default() };
        let saves = match e {
            4 | 8 => false,
            3 | 7 => n >= 4,
            _ => n >= 2,
        };
        assert_eq!(serves_entries(&KernelCall::HeadScreen(&a)), saves, "{n} entries of {e}");
        shared += saves as u32;
        let screen = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
        for other in [
            SpkHeadArgs { ops: SPK_HEAD_FULL | screen, ..a },
            SpkHeadArgs { ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, argmax_out: 1 << 13, ..a },
            SpkHeadArgs { row_sel: SPK_ROWS_COMMIT, ..a },
            SpkHeadArgs { ctl: 0, ..a },
            SpkHeadArgs { shortlist: 1 << 14, ..a },
            SpkHeadArgs { reserved: SPK_M2_HEAD_DRAFT, ..a },
            SpkHeadArgs { entry_rows: 0, ..a },
            SpkHeadArgs { head: SpkWeight { n: 44_800, ..head }, ..a },
            SpkHeadArgs { head: SpkWeight { k: 4096, ..head }, ..a },
            SpkHeadArgs { head: SpkWeight { format: TensorFormat::Mxfp8T16 as u32, ..head }, ..a },
        ] {
            assert!(!serves_entries(&KernelCall::HeadScreen(&other)), "{n} entries of {e}: {other:?}");
        }
    }
    assert_eq!(shared, 47);
}

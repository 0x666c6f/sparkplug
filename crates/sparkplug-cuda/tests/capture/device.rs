//! Exercise the real Device and rt.cpp with host stubs in place of CUDA.
use super::*;

mod lanes;
mod memory;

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
    safe fn capture_ends() -> i32;
    safe fn live_handles() -> i32;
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

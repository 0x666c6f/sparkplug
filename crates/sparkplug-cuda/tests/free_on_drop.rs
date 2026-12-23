//! A backend that is dropped gives its memory back while the process goes on (feature `cuda`). Needs a CUDA device.
//!
//! One test, with the process to itself: it frees addresses that by then could be those of another test.
#![cfg(feature = "cuda")]
use std::ffi::c_void;

use sparkplug_core::backend::*;
use sparkplug_cuda::{ffi, CudaBackend};

#[test]
fn a_dropped_backend_leaves_nothing_to_free() {
    // Made first, or its own memory could be where the backend's was.
    let mut rt = std::ptr::null_mut();
    // SAFETY: a valid out pointer.
    assert_eq!(unsafe { ffi::spk_rt_create(0, &mut rt) }, SPK_OK);
    // Every runtime of a process is in the one context of the device, and can free what another has allocated there.
    // CUDA refuses that for memory that is free already.
    // SAFETY: `rt` is live, and nobody uses the memory any more.
    let free = |dev: Dev, class: u32| unsafe { ffi::spk_rt_free(rt, dev as *mut c_void, class) };
    for host_visible in [false, true] {
        let mut b = if host_visible { CudaBackend::new_host_visible() } else { CudaBackend::new() }.expect("backend");
        let left = [MemClass::State, MemClass::Scratch, MemClass::Control, MemClass::Staging, MemClass::State].map(|class| {
            let pinned = host_visible || class == MemClass::Staging;
            (class, b.alloc(4 << 20, class).expect("alloc").dev, if pinned { SPK_MEM_STAGING } else { SPK_MEM_STATE })
        });
        // The last one, while the backend lives: so would memory be found that the drop has left. The drop goes on after it.
        assert_eq!(free(left[4].1, left[4].2), SPK_OK);
        drop(b);
        for (class, dev, mc) in left {
            assert_eq!(free(dev, mc), SPK_E_CUDA, "{class:?} memory was still allocated, host-visible {host_visible}");
        }
    }
    // SAFETY: made above, destroyed once.
    unsafe { ffi::spk_rt_destroy(rt) };
}

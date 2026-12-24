//! The host memory of an open SSD prefix cache against [`SsdCacheConfig::buffer_bytes`], which the memory plan of
//! `sparkplug serve` counts by (ADR-008, "Memory").
#[path = "common/mod.rs"]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::state::{HostStatePool, LostPrefixes};
use sparkplug_ssd_cache::sim::SimFs;
use sparkplug_ssd_cache::{SsdCacheConfig, SsdPrefixCache, SsdStatePool};

/// The system's allocator, and what each thread holds of it.
struct Counting;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
}

fn count(bytes: isize) {
    // A thread that is ending may have no counter any more.
    let _ = HELD.try_with(|held| held.set(held.get() + bytes));
}

// SAFETY: every call goes to the system's allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's contract is that of `System.alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's contract is that of `System.alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size as isize - layout.size() as isize);
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What an open cache and its pool hold beside the buffers: an empty index, a snapshot of nothing, the notes of two
/// slots, the hash threads. Far less than the smallest buffer of the first two configurations.
const BESIDE: u64 = 512 << 10;

#[test]
fn the_buffers_of_an_open_cache_are_those_that_are_planned() {
    let geometry = common::geometry();
    let defaults = SsdCacheConfig { min_free_bytes: 0, ..Default::default() };
    for (cfg, at_least) in [
        // Three chunks and two read buffers of 32 MiB each, and 8 MiB of staging.
        (defaults.clone(), 167 << 20),
        (SsdCacheConfig { chunks: 1, chunk_bytes: 1 << 20, read_buffer_bytes: 5 << 20, staging_bytes: 3 << 20, ..defaults.clone() }, 13 << 20),
        // Sizes that hold no record are made to hold one.
        (SsdCacheConfig { chunk_bytes: 0, read_buffer_bytes: 0, staging_bytes: 0, ..defaults }, 5 * (8 << 10)),
    ] {
        let mut backend = ReferenceBackend::new();
        let slots = HostStatePool::new(geometry, common::Setup::default().pool, &mut backend).unwrap();
        let names = common::names(&geometry);
        let planned = cfg.buffer_bytes(&names.layout());
        assert!(planned >= at_least + LostPrefixes::BYTES, "{planned} bytes for {cfg:?}, with 4 MiB of fingerprints");
        let before = HELD.get();
        let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(common::DIR), &names, cfg.clone()).unwrap();
        let pool = SsdStatePool::new(slots, cache, &cfg).unwrap();
        let held = (HELD.get() - before) as u64;
        assert!((planned..planned + BESIDE).contains(&held), "{held} bytes are held and {planned} planned for {cfg:?}");
        drop(pool);
    }
}

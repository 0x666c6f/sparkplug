//! An allocator that counts, per thread, what is asked of it.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

pub struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static HELD: Cell<isize> = const { Cell::new(0) };
}

fn count(bytes: isize) {
    // A thread that is ending may have no counters any more.
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + (bytes > 0) as usize));
    let _ = HELD.try_with(|c| c.set(c.get() + bytes));
}

// SAFETY: every call goes to the system's allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's contract is that of `System.alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(-(layout.size() as isize));
        count(size as isize);
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

pub struct Measured {
    /// Calls that asked for memory.
    pub allocations: usize,
    /// Bytes more than before that are not freed.
    pub held: isize,
}

/// Runs `f` and counts what this thread allocates in it.
pub fn measured<T>(f: impl FnOnce() -> T) -> (T, Measured) {
    let before = (ALLOCATIONS.get(), HELD.get());
    let result = f();
    (result, Measured { allocations: ALLOCATIONS.get() - before.0, held: HELD.get() - before.1 })
}

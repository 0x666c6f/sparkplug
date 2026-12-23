//! What `verify` needs for a file that is larger than memory. This is the one test of its process: it asks the allocator
//! for the largest block that any thread has taken. CPU only, tiny fixtures.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use sparkplug_core::RecipeId;
use sparkplug_format::fixture::{self, Unsealed};
use sparkplug_format::{verify, FormatError};

/// The system's allocator. It notes the largest block that it was asked for.
struct Noting;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes on to `System` as it came.
unsafe impl GlobalAlloc for Noting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        LARGEST.fetch_max(size, Relaxed);
        System.realloc(p, l, size)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Noting = Noting;

/// The padding before a tensor is as long as the file says, and a file with holes can say anything. It is read piece by
/// piece like the rest, to its last byte. It was read into one block.
#[test]
fn the_padding_before_a_tensor_takes_no_memory_of_its_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output;
    let good = Unsealed::read(&path).unwrap();
    // The last tensor of the file, moved to the end of a section that is 40 MiB longer.
    let gap = 40 << 20;
    let mut u = good.clone();
    let last = u.tensors.len() - 1;
    let (at, bytes, section) = (u.tensors[last].offset as usize, u.tensors[last].bytes as usize, u.tensors[last].section_index as usize);
    assert_eq!(u.sections[section].offset + u.sections[section].bytes, (at + bytes) as u64, "it ends its section");
    u.bytes.splice(at..at, std::iter::repeat_n(0, gap));
    u.tensors[last].offset += gap as u64;
    u.sections[section].bytes += gap as u64;
    u.header.footer_offset += gap as u64;
    u.header.file_bytes += gap as u64;
    let p = dir.path().join("gap.splug");
    std::fs::write(&p, u.clone().seal()).unwrap();
    LARGEST.store(0, Relaxed);
    let r = verify(&p, None).unwrap();
    let largest = LARGEST.load(Relaxed);
    assert!(r.bytes_read > gap as u64 && largest < gap / 2, "a block of {largest} bytes");

    for off in [0, gap / 2 + 1, gap - 1] {
        let mut damaged = u.clone();
        damaged.bytes[at + off] = 1;
        std::fs::write(&p, damaged.seal()).unwrap();
        match verify(&p, None) {
            Err(FormatError::Invalid(m)) => assert_eq!(m, format!("non-zero padding before {}", u.tensors[last].name)),
            other => panic!("byte {off}: {other:?}"),
        }
    }
}

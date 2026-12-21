//! Zero page-cache bloat on a unified-memory machine: once the converter or the verifier has
//! streamed a byte range it will not read again, its pages are dropped with
//! `posix_fadvise(POSIX_FADV_DONTNEED)`.
//!
//! On GB10 the page cache competes with the GPU for the same 128 GB. Spark A Track 2 measured
//! −22.06 GiB of resident page cache from dropping streamed checkpoint and artifact pages. Pages
//! of the *served* artifact are never dropped here: residency tiers A / A′ serve from the page
//! cache (`MmapStore`). Dirty pages are first written back (the kernel starts writeback for them),
//! so callers drop written ranges after `sync_all`. Elsewhere than Linux this is a no-op.
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};

static DROPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static DROP_CALLS: AtomicU64 = AtomicU64::new(0);

/// Advises the kernel that `[offset, offset + len)` of `file` is not needed; `len == 0` means to
/// the end of the file. Returns whether the advice was accepted.
pub fn drop_range(file: &File, offset: u64, len: u64) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for the duration of the call; fadvise changes no memory.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), offset as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
        if rc == 0 {
            let n = if len == 0 { file.metadata().map(|m| m.len().saturating_sub(offset)).unwrap_or(0) } else { len };
            DROPPED_BYTES.fetch_add(n, Ordering::Relaxed);
            DROP_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
        false
    }
}

/// Drops a whole file's pages (after it has been written and synced, or fully read).
pub fn drop_file(file: &File) -> bool {
    drop_range(file, 0, 0)
}

/// Bytes this process has advised away since start (observability and tests).
pub fn dropped_bytes() -> u64 {
    DROPPED_BYTES.load(Ordering::Relaxed)
}

/// Accepted `posix_fadvise(DONTNEED)` calls since start.
pub fn drop_calls() -> u64 {
    DROP_CALLS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[cfg(target_os = "linux")]
    #[test]
    fn dropping_a_range_is_accepted_and_counted() {
        let mut f = tempfile::tempfile().unwrap();
        f.write_all(&vec![7u8; 1 << 20]).unwrap();
        f.sync_all().unwrap();
        let before = dropped_bytes();
        assert!(drop_range(&f, 4096, 65536));
        assert!(drop_file(&f));
        assert!(dropped_bytes() - before >= 65536 + (1 << 20));
        assert!(drop_calls() >= 2);
    }
}

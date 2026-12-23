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
use std::os::unix::fs::FileExt;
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

/// Bytes that [`stream`] reads at a time.
pub(crate) const CHUNK: usize = 8 << 20;

/// Gives `[off, off + len)` of `file` to `f`, at most `chunk` bytes at a time and in their order, and drops the pages.
/// While `f` has one piece, the next is read into the other of the two `buffers`: neither the disk nor the
/// processor waits for the other.
pub(crate) fn stream(file: &File, (off, len): (u64, u64), chunk: usize, buffers: &mut [Vec<u8>; 2], f: &mut (dyn FnMut(&[u8]) + Send)) -> std::io::Result<()> {
    let read = |b: &mut Vec<u8>, pos: u64| -> std::io::Result<()> {
        b.resize((len - pos).min(chunk as u64) as usize, 0);
        file.read_exact_at(b, off + pos)?;
        drop_range(file, off + pos, b.len() as u64);
        Ok(())
    };
    let [now, next] = buffers;
    if len > 0 {
        read(now, 0)?;
    }
    let mut pos = 0;
    while pos < len {
        pos += now.len() as u64;
        if pos < len {
            rayon::join(|| f(now), || read(next, pos)).1?;
            std::mem::swap(now, next);
        } else {
            f(now);
        }
    }
    Ok(())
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

    /// Every byte once and in its place, however the length and the size of a piece meet. A file that ends too early
    /// is an error, and what there was before it has been given.
    #[test]
    fn a_range_is_streamed_whole_and_in_order() {
        let bytes: Vec<u8> = (0..10_000u32).flat_map(|i| (i.wrapping_mul(0x9E37_79B9) >> 8).to_le_bytes()).collect();
        let mut f = tempfile::tempfile().unwrap();
        f.write_all(&bytes).unwrap();
        let mut buffers = [Vec::new(), Vec::new()];
        let mut run = |off: usize, len: usize, chunk: usize| {
            let (mut got, mut longest) = (Vec::new(), 0);
            let r = stream(&f, (off as u64, len as u64), chunk, &mut buffers, &mut |b| {
                got.extend_from_slice(b);
                longest = longest.max(b.len());
            });
            assert!(longest <= chunk);
            (r.is_ok(), got)
        };
        for off in [0, 1, 4_096] {
            for len in [0, 1, 999, 1_000, 1_001, 2_000, 3_500, 30_000] {
                for chunk in [1_000, 1 << 20] {
                    assert!(run(off, len, chunk) == (true, bytes[off..off + len].to_vec()), "{len} bytes from {off} by {chunk}");
                }
            }
        }
        assert!(run(39_000, 2_500, 1_000) == (false, bytes[39_000..].to_vec()));
    }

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

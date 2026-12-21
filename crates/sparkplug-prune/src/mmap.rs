//! A read-only file mapping, placed the way the `.splug` loader places an artifact
//! (docs/WEIGHT_FORMAT.md §7.4): `MAP_SHARED | PROT_READ` at a 2 MiB-aligned address inside a
//! `PROT_NONE` reservation, so that file offset and virtual address agree modulo 2 MiB and the
//! 2 MiB-aligned record regions of a prune pack can be mapped with PMD entries.
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

use crate::error::{PruneError, Result};
use crate::mask::PackView;
use crate::payload::ALIGN_SECTION;

pub struct Mmap {
    reserve: *mut libc::c_void,
    reserve_len: usize,
    base: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only for its whole life and unmapped only on drop.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Mmap> {
        let file = File::open(path).map_err(|e| PruneError::io(path.display(), e))?;
        let len = file.metadata().map_err(|e| PruneError::io(path.display(), e))?.len() as usize;
        if len == 0 {
            return Err(PruneError::Truncated(format!("{} is empty", path.display())));
        }
        let reserve_len = len + ALIGN_SECTION;
        // SAFETY: an anonymous PROT_NONE reservation; checked for MAP_FAILED below.
        let reserve =
            unsafe { libc::mmap(std::ptr::null_mut(), reserve_len, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if reserve == libc::MAP_FAILED {
            return Err(PruneError::Io(format!("mmap reservation of {reserve_len} bytes: {}", std::io::Error::last_os_error())));
        }
        let aligned = (reserve as usize).div_ceil(ALIGN_SECTION) * ALIGN_SECTION;
        // SAFETY: [aligned, aligned + len) lies inside the reservation we own; MAP_FIXED replaces it.
        let base = unsafe { libc::mmap(aligned as *mut libc::c_void, len, libc::PROT_READ, libc::MAP_SHARED | libc::MAP_FIXED, file.as_raw_fd(), 0) };
        if base == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: unmapping the reservation created above.
            unsafe { libc::munmap(reserve, reserve_len) };
            return Err(PruneError::Io(format!("mmap of {}: {err}", path.display())));
        }
        Ok(Mmap { reserve, reserve_len, base: base as *const u8, len })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `base` maps `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: the reservation covers the file mapping; nothing borrows it past `self`.
        unsafe { libc::munmap(self.reserve, self.reserve_len) };
    }
}

/// A prune pack mapped from a file.
pub struct MappedPack {
    map: Mmap,
}

impl MappedPack {
    /// Maps the file and checks what [`PackView::parse`] checks.
    pub fn open(path: &Path) -> Result<MappedPack> {
        let map = Mmap::open(path)?;
        PackView::parse(map.bytes())?;
        Ok(MappedPack { map })
    }

    pub fn view(&self) -> Result<PackView<'_>> {
        PackView::parse(self.map.bytes())
    }

    pub fn bytes(&self) -> &[u8] {
        self.map.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapping_is_section_aligned_and_reads_the_file() {
        let dir = std::env::temp_dir().join(format!("sparkplug-prune-mmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blob.bin");
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let m = Mmap::open(&path).unwrap();
        assert_eq!(m.bytes(), &data[..]);
        assert_eq!((m.len(), m.is_empty()), (10_000, false));
        assert_eq!(m.bytes().as_ptr() as usize % ALIGN_SECTION, 0, "file offset ≡ address modulo 2 MiB");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Mmap::open(&path), Err(PruneError::Truncated(_))));
        assert!(matches!(Mmap::open(&dir.join("missing")), Err(PruneError::Io(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

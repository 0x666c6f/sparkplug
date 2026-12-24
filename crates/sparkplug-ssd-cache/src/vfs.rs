//! The file operations the store is built on, as a seam.
//!
//! Two adapters: [`crate::os::OsVfs`] (real files: `O_DIRECT`, `fdatasync`, hole punching, `flock`)
//! and [`crate::sim::SimFs`] (memory, with every unsynced byte and directory operation tracked so
//! that a test can crash the store at any operation and reopen what a power cut would leave).
//! The store never touches `std::fs` directly, so every byte it writes passes a crash point.
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::format::BLOCK;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpenOpts {
    /// Create the file if it does not exist.
    pub create: bool,
    pub write: bool,
    /// Ask for `O_DIRECT`. Whether it was granted is [`VFile::is_direct`].
    pub direct: bool,
}

impl OpenOpts {
    pub const READ: OpenOpts = OpenOpts { create: false, write: false, direct: false };
    pub const CREATE: OpenOpts = OpenOpts { create: true, write: true, direct: false };
    pub const WRITE: OpenOpts = OpenOpts { create: false, write: true, direct: false };

    pub fn direct(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub name: String,
    pub is_dir: bool,
    pub len: u64,
    /// Bytes of storage the file occupies (holes excluded).
    pub allocated: u64,
    /// Seconds since the epoch of the last modification (a logical clock in the simulation).
    pub modified: u64,
}

pub trait VFile: Send + Sync {
    /// Fills `buf` from `offset`; a short file is an error.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Writes all of `data` at `offset`, extending the file as needed.
    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()>;
    /// `fdatasync`: the file's bytes and length are durable when this returns `Ok`.
    fn sync_data(&self) -> io::Result<()>;
    fn set_len(&self, len: u64) -> io::Result<()>;
    /// The file's length in bytes.
    fn size(&self) -> io::Result<u64>;
    /// Bytes of storage the file occupies.
    fn allocated(&self) -> io::Result<u64>;
    /// Returns `[offset, offset + len)` to the filesystem without changing the file's length;
    /// `Ok(false)` where the filesystem cannot.
    fn punch(&self, offset: u64, len: u64) -> io::Result<bool>;
    /// Gives `[offset, offset + len)` storage, and changes neither the file's length nor what is in it: what
    /// is written there later needs no more. After an error a part of it may have some. `Ok(false)` where the
    /// filesystem cannot.
    fn reserve(&self, offset: u64, len: u64) -> io::Result<bool>;
    /// Takes an exclusive advisory lock without waiting; `Ok(false)` if another holder has it. The
    /// lock lasts as long as this handle.
    fn try_lock(&self) -> io::Result<bool>;
    /// Asks the kernel to forget cached pages of a range (buffered files; a no-op otherwise).
    fn drop_cache(&self, offset: u64, len: u64);
    /// Whether I/O on this handle bypasses the page cache.
    fn is_direct(&self) -> bool;
}

pub trait Vfs: Send + Sync + 'static {
    fn create_dir_all(&self, dir: &Path) -> io::Result<()>;
    /// Every entry of `dir`, sorted by name. One that is there but cannot be looked at is an error:
    /// a caller takes what is not listed for deleted.
    fn list(&self, dir: &Path) -> io::Result<Vec<DirEntry>>;
    fn open(&self, path: &Path, opts: OpenOpts) -> io::Result<Arc<dyn VFile>>;
    /// Whether the drive has `bytes` at `offset` of a file, and not the page cache alone: after a flush that failed, a
    /// reader sees them all the same. The drive may still have them in a cache of its own. `None` where nobody can
    /// tell, because there is no direct I/O. An error is no answer. It can be that of an earlier write, and then the
    /// next look gets one.
    fn on_drive(&self, path: &Path, offset: u64, bytes: &[u8]) -> io::Result<Option<bool>>;
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;
    fn remove_file(&self, path: &Path) -> io::Result<()>;
    /// Removes an empty directory.
    fn remove_dir(&self, dir: &Path) -> io::Result<()>;
    /// Makes the creations, renames and removals of `dir`'s entries durable.
    fn sync_dir(&self, dir: &Path) -> io::Result<()>;
    /// Bytes an unprivileged process may still allocate on `dir`'s filesystem.
    fn free_bytes(&self, dir: &Path) -> io::Result<u64>;
}

/// A heap buffer whose start is aligned to [`BLOCK`], as `O_DIRECT` requires, without any unsafe
/// code: a `Vec` over-allocated by one block and sliced at its first aligned byte.
pub struct AlignedBuf {
    raw: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedBuf {
    /// `len` zero bytes, block-aligned. Allocated once; the store never grows one.
    pub fn new(len: usize) -> AlignedBuf {
        let raw = vec![0u8; AlignedBuf::allocation(len as u64) as usize];
        let start = raw.as_ptr().align_offset(BLOCK as usize);
        assert!(start < BLOCK as usize, "a byte buffer can always be aligned to a block");
        AlignedBuf { raw, start, len }
    }

    /// What a buffer of `len` bytes takes.
    pub(crate) fn allocation(len: u64) -> u64 {
        len + BLOCK
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.raw[self.start..self.start + self.len]
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_aligned_buffer_starts_on_a_block_and_is_zeroed() {
        for len in [0usize, 1, 4095, 4096, 4097, 1 << 20] {
            let mut b = AlignedBuf::new(len);
            assert_eq!(b.len(), len);
            assert_eq!(b.as_ptr() as usize % BLOCK as usize, 0, "length {len}");
            assert!(b.iter().all(|&x| x == 0));
            if len > 0 {
                b[len - 1] = 7;
                assert_eq!(b[len - 1], 7);
            }
        }
    }
}

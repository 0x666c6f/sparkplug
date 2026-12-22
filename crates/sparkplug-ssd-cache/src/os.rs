//! The real files: `O_DIRECT` where the filesystem grants it, `fdatasync`, hole punching, `flock`
//! and `statvfs`. Linux is the platform this is tested on; other Unix systems get buffered I/O and
//! no hole punching.
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::Arc;

use crate::vfs::{DirEntry, OpenOpts, VFile, Vfs};

/// The operating system's filesystem.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsVfs;

struct OsFile {
    file: File,
    direct: bool,
}

fn open_with(path: &Path, opts: OpenOpts, direct: bool) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.read(true).write(opts.write).create(opts.create);
    #[cfg(target_os = "linux")]
    if direct {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_DIRECT);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = direct;
    o.open(path)
}

impl Vfs for OsVfs {
    fn create_dir_all(&self, dir: &Path) -> io::Result<()> {
        std::fs::create_dir_all(dir)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<DirEntry>> {
        let mut out = vec![];
        for e in std::fs::read_dir(dir)? {
            let e = e?;
            let m = match e.metadata() {
                Ok(m) => m,
                // Removed between the listing and the stat: simply not listed.
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                // It is there. A caller that did not hear of it would take it for missing.
                Err(err) => return Err(err),
            };
            out.push(DirEntry {
                name: e.file_name().to_string_lossy().into_owned(),
                is_dir: m.is_dir(),
                len: m.len(),
                allocated: m.blocks() * 512,
                modified: m.mtime().max(0) as u64,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn open(&self, path: &Path, opts: OpenOpts) -> io::Result<Arc<dyn VFile>> {
        if opts.direct && cfg!(target_os = "linux") {
            match open_with(path, opts, true) {
                Ok(file) => return Ok(Arc::new(OsFile { file, direct: true })),
                // The filesystem does not do direct I/O (tmpfs before Linux 6.6, some overlays).
                Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(Arc::new(OsFile { file: open_with(path, opts, false)?, direct: false }))
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        std::fs::rename(from, to)
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        std::fs::remove_file(path)
    }

    fn remove_dir(&self, dir: &Path) -> io::Result<()> {
        std::fs::remove_dir(dir)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn free_bytes(&self, dir: &Path) -> io::Result<u64> {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL byte"))?;
        let mut st = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
        // SAFETY: `path` is a NUL-terminated string that outlives the call and `st` is writable
        // storage of the right type; `statvfs` fills it when it returns 0.
        let rc = unsafe { libc::statvfs(path.as_ptr(), st.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: zero-initialized above (every field is an integer) and filled by the kernel.
        let st = unsafe { st.assume_init() };
        // The field types differ between platforms (u64 on Linux, u32 elsewhere).
        #[allow(clippy::unnecessary_cast)]
        Ok(st.f_bavail as u64 * st.f_frsize as u64)
    }
}

impl VFile for OsFile {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.file.read_exact_at(buf, offset)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        self.file.write_all_at(data, offset)
    }

    fn sync_data(&self) -> io::Result<()> {
        self.file.sync_data()
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        self.file.set_len(len)
    }

    fn size(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn allocated(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.blocks() * 512)
    }

    fn punch(&self, offset: u64, len: u64) -> io::Result<bool> {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            if len == 0 {
                return Ok(true);
            }
            // SAFETY: the descriptor is open for the duration of the call; fallocate touches no memory.
            let rc = unsafe {
                libc::fallocate(self.file.as_raw_fd(), libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, offset as libc::off_t, len as libc::off_t)
            };
            if rc == 0 {
                return Ok(true);
            }
            let e = io::Error::last_os_error();
            match e.raw_os_error() {
                Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS) => Ok(false),
                _ => Err(e),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
            Ok(false)
        }
    }

    fn try_lock(&self) -> io::Result<bool> {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for the duration of the call; flock touches no memory.
        let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let e = io::Error::last_os_error();
        if e.raw_os_error() == Some(libc::EWOULDBLOCK) {
            Ok(false)
        } else {
            Err(e)
        }
    }

    fn drop_cache(&self, offset: u64, len: u64) {
        #[cfg(target_os = "linux")]
        if !self.direct {
            use std::os::fd::AsRawFd;
            // SAFETY: the descriptor is open for the duration of the call; fadvise changes no memory.
            unsafe { libc::posix_fadvise(self.file.as_raw_fd(), offset as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    fn is_direct(&self) -> bool {
        self.direct
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::BLOCK;
    use crate::vfs::AlignedBuf;

    #[test]
    fn direct_files_round_trip_aligned_blocks_and_report_their_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seg");
        let f = OsVfs.open(&path, OpenOpts::CREATE.direct(true)).unwrap();
        let mut w = AlignedBuf::new(3 * BLOCK as usize);
        for (i, b) in w.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        f.write_at(BLOCK, &w).unwrap();
        f.sync_data().unwrap();
        assert_eq!(f.size().unwrap(), 4 * BLOCK);
        let mut r = AlignedBuf::new(2 * BLOCK as usize);
        f.read_at(2 * BLOCK, &mut r).unwrap();
        assert_eq!(&r[..], &w[BLOCK as usize..]);
        // Reading past the end is an error, not a short read.
        assert!(f.read_at(3 * BLOCK, &mut r).is_err());
        // The same bytes through a second, buffered handle.
        let g = OsVfs.open(&path, OpenOpts::READ).unwrap();
        assert!(!g.is_direct());
        let mut plain = vec![0u8; 100];
        g.read_at(BLOCK + 5, &mut plain).unwrap();
        assert_eq!(&plain[..], &w[5..105]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn punching_a_hole_returns_its_blocks_and_reads_back_as_zeros() {
        let dir = tempfile::tempdir().unwrap();
        let f = OsVfs.open(&dir.path().join("seg"), OpenOpts::CREATE.direct(true)).unwrap();
        let mut w = AlignedBuf::new(64 * BLOCK as usize);
        w.fill(0xA5);
        f.write_at(0, &w).unwrap();
        f.sync_data().unwrap();
        let before = f.allocated().unwrap();
        assert!(before >= 64 * BLOCK);
        if !f.punch(8 * BLOCK, 32 * BLOCK).unwrap() {
            eprintln!("this filesystem cannot punch holes; nothing to check");
            return;
        }
        assert_eq!(f.size().unwrap(), 64 * BLOCK, "the length is kept");
        assert_eq!(before - f.allocated().unwrap(), 32 * BLOCK, "exactly the punched blocks are returned");
        let mut r = AlignedBuf::new(64 * BLOCK as usize);
        f.read_at(0, &mut r).unwrap();
        assert!(r[..8 * BLOCK as usize].iter().all(|&b| b == 0xA5));
        assert!(r[8 * BLOCK as usize..40 * BLOCK as usize].iter().all(|&b| b == 0));
        assert!(r[40 * BLOCK as usize..].iter().all(|&b| b == 0xA5));
        // Punching the same range again is harmless.
        assert!(f.punch(8 * BLOCK, 32 * BLOCK).unwrap());
    }

    /// An entry that is there and cannot be examined must not look like one that is not there: the
    /// store would take a manifest it does not see for a namespace that has none.
    #[test]
    fn an_entry_that_cannot_be_examined_fails_the_listing() {
        use std::os::unix::fs::PermissionsExt;
        // SAFETY: geteuid has no preconditions and cannot fail.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("root may examine everything; nothing to check");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("ns");
        OsVfs.create_dir_all(&sub).unwrap();
        OsVfs.open(&sub.join("MANIFEST"), OpenOpts::CREATE).unwrap();
        // Readable but not searchable: the names can be listed, the files not examined.
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o400)).unwrap();
        let listed = OsVfs.list(&sub);
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(listed.map_err(|e| e.kind()), Err(io::ErrorKind::PermissionDenied));
        assert_eq!(OsVfs.list(&sub).unwrap().len(), 1);
    }

    #[test]
    fn a_lock_excludes_a_second_holder_until_the_first_handle_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("LOCK");
        let a = OsVfs.open(&path, OpenOpts::CREATE).unwrap();
        assert!(a.try_lock().unwrap());
        let b = OsVfs.open(&path, OpenOpts::CREATE).unwrap();
        assert!(!b.try_lock().unwrap());
        drop(a);
        assert!(b.try_lock().unwrap());
    }

    #[test]
    fn directories_list_rename_remove_and_report_free_space() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("ns-00");
        OsVfs.create_dir_all(&sub).unwrap();
        let f = OsVfs.open(&sub.join("a.tmp"), OpenOpts::CREATE).unwrap();
        f.write_at(0, b"hello").unwrap();
        f.sync_data().unwrap();
        OsVfs.rename(&sub.join("a.tmp"), &sub.join("a")).unwrap();
        OsVfs.sync_dir(&sub).unwrap();
        let names: Vec<(String, bool, u64)> = OsVfs.list(&sub).unwrap().into_iter().map(|e| (e.name, e.is_dir, e.len)).collect();
        assert_eq!(names, vec![("a".to_string(), false, 5)]);
        assert!(OsVfs.list(dir.path()).unwrap()[0].is_dir);
        assert!(OsVfs.free_bytes(dir.path()).unwrap() > 0);
        assert!(OsVfs.open(&sub.join("missing"), OpenOpts::READ).is_err());
        OsVfs.remove_file(&sub.join("a")).unwrap();
        OsVfs.remove_dir(&sub).unwrap();
        assert!(OsVfs.list(dir.path()).unwrap().is_empty());
    }
}

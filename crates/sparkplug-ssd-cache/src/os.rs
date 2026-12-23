//! The real files: `O_DIRECT` where the filesystem grants it, `fdatasync`, hole punching, `flock`
//! and `statvfs`. Linux is the platform this is tested on; other Unix systems get buffered I/O and
//! no hole punching.
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::Arc;

use crate::format::{align_up, BLOCK};
use crate::vfs::{AlignedBuf, DirEntry, OpenOpts, VFile, Vfs};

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
                // Removed between the listing and the stat. Any other error is not an absence.
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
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

    fn on_drive(&self, path: &Path, offset: u64, bytes: &[u8]) -> io::Result<Option<bool>> {
        if cfg!(not(target_os = "linux")) {
            return Ok(None);
        }
        let file = match open_with(path, OpenOpts::READ, true) {
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => return Ok(None),
            opened => opened?,
        };
        let start = offset / BLOCK * BLOCK;
        let mut buf = AlignedBuf::new((align_up(offset + bytes.len() as u64, BLOCK) - start) as usize);
        let mut n = 0;
        // Pages that wait to be written are written first. One whose write has failed waits no more: it is left out,
        // and the read finds what the drive has instead, or reports the error of that write.
        while n as u64 % BLOCK == 0 {
            match file.read_at(&mut buf[n..], start + n as u64) {
                Ok(0) => break,
                // Less than a block is the end of the file.
                Ok(got) => n += got,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(Some(buf[..n].get((offset - start) as usize..).is_some_and(|there| there.starts_with(bytes))))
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

/// Calls `call` again for as long as a signal gets in its way.
#[cfg(target_os = "linux")]
fn uninterrupted<T>(mut call: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match call() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            done => return done,
        }
    }
}

#[cfg(target_os = "linux")]
impl OsFile {
    /// `Ok(false)` if the filesystem does not know `mode`.
    fn fallocate(&self, mode: libc::c_int, offset: u64, len: u64) -> io::Result<bool> {
        use std::os::fd::AsRawFd;
        if len == 0 {
            return Ok(true);
        }
        uninterrupted(|| {
            // SAFETY: the descriptor is open for the duration of the call; fallocate touches no memory.
            let rc = unsafe { libc::fallocate(self.file.as_raw_fd(), mode, offset as libc::off_t, len as libc::off_t) };
            if rc == 0 {
                return Ok(true);
            }
            let e = io::Error::last_os_error();
            match e.raw_os_error() {
                Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS) => Ok(false),
                _ => Err(e),
            }
        })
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

    #[cfg(target_os = "linux")]
    fn punch(&self, offset: u64, len: u64) -> io::Result<bool> {
        self.fallocate(libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, offset, len)
    }

    #[cfg(target_os = "linux")]
    fn reserve(&self, offset: u64, len: u64) -> io::Result<bool> {
        self.fallocate(libc::FALLOC_FL_KEEP_SIZE, offset, len)
    }

    #[cfg(not(target_os = "linux"))]
    fn punch(&self, _offset: u64, _len: u64) -> io::Result<bool> {
        Ok(false)
    }

    #[cfg(not(target_os = "linux"))]
    fn reserve(&self, _offset: u64, _len: u64) -> io::Result<bool> {
        Ok(false)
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
    fn a_signal_is_no_answer() {
        let mut calls = 0;
        let done = uninterrupted(|| {
            calls += 1;
            match calls {
                1 | 2 => Err(io::Error::from_raw_os_error(libc::EINTR)),
                n => Ok(n),
            }
        });
        assert_eq!(done.unwrap(), 3);
        let failed: io::Result<()> = uninterrupted(|| Err(io::Error::from_raw_os_error(libc::EIO)));
        assert_eq!(failed.unwrap_err().raw_os_error(), Some(libc::EIO));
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
        let punched = f.punch(8 * BLOCK, 32 * BLOCK).unwrap();
        assert_eq!(f.size().unwrap(), 64 * BLOCK, "the length is kept");
        let mut r = AlignedBuf::new(64 * BLOCK as usize);
        f.read_at(0, &mut r).unwrap();
        if !punched {
            // A filesystem without holes says so, and leaves the file as it was.
            assert_eq!(f.allocated().unwrap(), before);
            assert!(r.iter().all(|&b| b == 0xA5));
            return;
        }
        assert_eq!(before - f.allocated().unwrap(), 32 * BLOCK, "exactly the punched blocks are returned");
        assert!(r[..8 * BLOCK as usize].iter().all(|&b| b == 0xA5));
        assert!(r[8 * BLOCK as usize..40 * BLOCK as usize].iter().all(|&b| b == 0));
        assert!(r[40 * BLOCK as usize..].iter().all(|&b| b == 0xA5));
        // Punching the same range again is harmless.
        assert!(f.punch(8 * BLOCK, 32 * BLOCK).unwrap());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_drive_is_asked_for_the_very_bytes() {
        const B: usize = BLOCK as usize;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest");
        let f = OsVfs.open(&path, OpenOpts::CREATE).unwrap();
        let mut bytes: Vec<u8> = (0..3 * B + 100).map(|i| (i % 251) as u8).collect();
        f.write_at(0, &bytes).unwrap();
        f.sync_data().unwrap();
        let has = |offset: usize, bytes: &[u8]| OsVfs.on_drive(&path, offset as u64, bytes).unwrap();
        // Where there is no direct I/O nobody can tell.
        let direct = open_with(&path, OpenOpts::READ, true).is_ok();
        let (yes, no) = (direct.then_some(true), direct.then_some(false));
        for (from, to) in [(0, bytes.len()), (B, 2 * B), (5, 15), (B - 3, 2 * B + 3), (3 * B, bytes.len()), (bytes.len() - 1, bytes.len())] {
            assert_eq!(has(from, &bytes[from..to]), yes, "{from}..{to}");
            let mut others = bytes[from..to].to_vec();
            *others.last_mut().unwrap() ^= 1;
            assert_eq!(has(from, &others), no, "{from}..{to}");
        }
        // The file ends where it ends, also in the middle of a block.
        for past in [bytes.len(), 4 * B, 9 * B + 1] {
            assert_eq!(has(past, &[0]), no, "{past}");
        }
        bytes.push(0);
        assert_eq!(has(3 * B, &bytes[3 * B..]), no);
        // What was written and not flushed gets there first.
        bytes[B..2 * B].fill(7);
        f.write_at(BLOCK, &bytes[B..2 * B]).unwrap();
        assert_eq!(has(B, &bytes[B..2 * B]), yes);
        assert_eq!(OsVfs.on_drive(&dir.path().join("another"), 0, &[1]).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn reserved_storage_changes_nothing_that_a_reader_sees() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest");
        let f = OsVfs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, b"frame").unwrap();
        f.sync_data().unwrap();
        let before = f.allocated().unwrap();
        if !f.reserve(BLOCK, 32 * BLOCK).unwrap() {
            assert_eq!(f.allocated().unwrap(), before, "a filesystem that cannot says so, and leaves the file as it was");
            return;
        }
        let held = f.allocated().unwrap();
        assert!(f.size().unwrap() == 5 && held >= before + 32 * BLOCK, "{before} and then {held} bytes");
        drop(f);
        // Another process finds it, and what it writes there takes no more.
        let f = OsVfs.open(&path, OpenOpts::WRITE).unwrap();
        f.write_at(BLOCK, &[7; 3 * BLOCK as usize]).unwrap();
        f.sync_data().unwrap();
        assert_eq!((f.size().unwrap(), f.allocated().unwrap()), (4 * BLOCK, held));
        let mut start = [1; BLOCK as usize];
        f.read_at(0, &mut start).unwrap();
        assert!(start.starts_with(b"frame") && start[5..].iter().all(|&b| b == 0));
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

    /// A listing that leaves out a file it cannot stat says that the file does not exist, and the
    /// store deletes what it takes for orphans.
    #[test]
    fn a_listing_is_complete_or_an_error() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("ns-00");
        OsVfs.create_dir_all(&sub).unwrap();
        for name in ["MANIFEST-1", "seg-1", "seg-2"] {
            OsVfs.open(&sub.join(name), OpenOpts::CREATE).unwrap();
        }
        // Readable but not searchable: the names can be listed, none of them can be looked at.
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o444)).unwrap();
        let listed = OsVfs.list(&sub);
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).unwrap();
        match listed {
            // Permissions do not bind the superuser.
            Ok(entries) => assert_eq!(entries.len(), 3, "{entries:?}"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied),
        }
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

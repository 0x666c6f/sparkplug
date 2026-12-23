//! What can be known of a file before anything is done to it: whether it could be written, and whether
//! two paths lead to the same one. Nothing here opens, makes or empties a file.
use std::ffi::{CString, OsStr};
use std::io::{Error, ErrorKind, Result};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

/// Whether this process may open `path` for `mode` (`access(2)`).
pub fn access(path: &Path, mode: libc::c_int) -> Result<()> {
    let path = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: `path` is a NUL-terminated string that outlives the call.
    match unsafe { libc::access(path.as_ptr(), mode) } {
        0 => Ok(()),
        _ => Err(Error::last_os_error()),
    }
}

/// The folder that a file is in, or would be made in.
fn folder(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// Whether a file could be written at `path`: the one that is there, or a new one. Room on the drive is not
/// looked at.
pub fn writable(path: &Path) -> Result<()> {
    let a_folder = || Error::from_raw_os_error(libc::EISDIR);
    match path.metadata() {
        Ok(m) if m.is_dir() => Err(a_folder()),
        Ok(_) => access(path, libc::W_OK),
        Err(e) if e.kind() != ErrorKind::NotFound || path.file_name().is_none() => Err(e),
        // With a slash at its end it names a folder that is not there either.
        Err(_) if path.as_os_str().as_bytes().ends_with(b"/") => Err(a_folder()),
        Err(_) => access(folder(path), libc::W_OK | libc::X_OK),
    }
}

/// Whether what is written to one of these paths would overwrite the other, be the file there yet or not. A device
/// or a pipe keeps nothing that could be overwritten.
pub fn same_file(a: &Path, b: &Path) -> bool {
    identity(a).is_some_and(|a| identity(b) == Some(a))
}

/// The inode of a file; of one that is not there yet, that of its folder and the name it would have in it.
fn identity(path: &Path) -> Option<(u64, u64, Option<&OsStr>)> {
    match path.metadata() {
        Ok(m) => m.is_file().then(|| (m.dev(), m.ino(), None)),
        Err(_) => {
            let m = folder(path).metadata().ok()?;
            Some((m.dev(), m.ino(), Some(path.file_name()?)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::Permissions;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_file_that_could_be_written_is_neither_made_nor_emptied() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        std::fs::write(at("old"), "kept").unwrap();
        for path in [at("old"), at("new"), "/dev/null".into()] {
            writable(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        assert_eq!((std::fs::read_to_string(at("old")).unwrap().as_str(), at("new").exists()), ("kept", false));
        let why = |path: &Path| writable(path).unwrap_err().raw_os_error();
        assert_eq!(why(dir.path()), Some(libc::EISDIR));
        assert_eq!(why(&at("new/")), Some(libc::EISDIR), "a folder in name");
        assert_eq!(why(&at("missing/new")), Some(libc::ENOENT));
        assert_eq!(why(&at("old/new")), Some(libc::ENOTDIR));
        assert_eq!(why(Path::new("")), Some(libc::ENOENT));
        let here = access(Path::new("."), libc::W_OK | libc::X_OK).is_ok();
        assert_eq!(writable(Path::new("a-new-file")).is_ok(), here, "a name alone is one in the current folder");
    }

    #[test]
    fn a_file_this_user_may_not_write_is_found_and_so_is_a_locked_folder() {
        let dir = tempfile::tempdir().unwrap();
        let (file, folder) = (dir.path().join("file"), dir.path().join("folder"));
        std::fs::write(&file, "").unwrap();
        std::fs::create_dir(&folder).unwrap();
        std::fs::set_permissions(&file, Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&folder, Permissions::from_mode(0o555)).unwrap();
        // SAFETY: `geteuid` takes nothing, touches no memory and cannot fail.
        let root = unsafe { libc::geteuid() } == 0;
        for path in [file, folder.join("new")] {
            let found = writable(&path).map_err(|e| e.kind());
            assert_eq!(found, if root { Ok(()) } else { Err(ErrorKind::PermissionDenied) }, "{}", path.display());
        }
    }

    #[test]
    fn one_file_is_known_by_all_its_paths() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        std::fs::write(at("file"), "").unwrap();
        std::fs::write(at("other"), "").unwrap();
        std::fs::create_dir(at("folder")).unwrap();
        std::fs::hard_link(at("file"), at("hard")).unwrap();
        std::os::unix::fs::symlink(at("file"), at("soft")).unwrap();
        std::os::unix::fs::symlink(dir.path(), at("folder/up")).unwrap();
        for name in ["file", "./file", "hard", "soft", "folder/../file", "folder/up/file"] {
            assert!(same_file(&at("file"), &at(name)), "{name}");
        }
        assert!(same_file(&at("new"), &at("folder/up/new")) && same_file(Path::new("new"), Path::new("./new")), "one that is not there yet");
        for (a, b) in [("file", "other"), ("new", "newer"), ("new", "folder/new"), ("file", "new"), ("missing/new", "missing/new")] {
            assert!(!same_file(&at(a), &at(b)), "{a} and {b}");
        }
        assert!(!same_file(Path::new("/dev/null"), Path::new("/dev/null")), "nothing written there is ever overwritten");
    }
}

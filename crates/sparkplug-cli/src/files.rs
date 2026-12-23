//! What can be known of a file before anything is done to it: whether it could be written, and whether
//! two paths lead to the same one. Nothing here opens, makes or empties a file, but for [`replace`].
use std::ffi::{CString, OsStr};
use std::fs::File;
use std::io::{Error, ErrorKind, Result, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::fail::{self, Fail, IO};

/// The file of `--config`. Whatever command runs has read it, and the next start needs it.
static CONFIG: OnceLock<PathBuf> = OnceLock::new();

/// From now on [`spares`] refuses this file as well.
pub fn spare_config(path: &Path) {
    let _ = CONFIG.set(path.into());
}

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

/// Refuses `path` as the place of a result if it is one of the files that the command reads, `read`, each with what to
/// call it, or the file of `--config`.
pub fn spares<'a>(path: &Path, read: impl IntoIterator<Item = (&'a str, &'a Path)>) -> fail::Result<()> {
    let config = CONFIG.get().map(|file| ("--config", file.as_path()));
    match read.into_iter().chain(config).find(|(_, file)| same_file(file, path)) {
        Some((name, _)) => Err(Fail::usage(format!("{}: this is also {name}, and would overwrite it", path.display()))),
        None => Ok(()),
    }
}

/// Refuses `path` as the place of a result before there is one: a file that the command reads ([`spares`]), and one that
/// cannot be written.
pub fn output<'a>(path: &Path, read: impl IntoIterator<Item = (&'a str, &'a Path)>) -> fail::Result<()> {
    spares(path, read)?;
    writable(path).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))
}

/// The file that `path` leads to, and the one beside it that [`replace`] writes first.
fn unfinished(path: &Path) -> (PathBuf, PathBuf) {
    let file = path.canonicalize().unwrap_or_else(|_| path.into());
    let mut name = file.clone().into_os_string();
    name.push(".tmp");
    (file, name.into())
}

/// Whether [`replace`] could write at `path`.
pub fn replaceable(path: &Path) -> Result<()> {
    writable(&unfinished(path).1)
}

/// Writes the file at `path` whole or not at all: whoever reads it, after a crash of the machine too, finds what was
/// there or `text`. A link stays a link, and the file that it leads to is replaced.
pub fn replace(path: &Path, text: &str) -> Result<()> {
    let (file, unfinished) = unfinished(path);
    let write = || {
        let mut new = File::create(&unfinished)?;
        new.write_all(text.as_bytes())?;
        new.sync_all()?;
        std::fs::rename(&unfinished, &file)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&unfinished);
    })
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

    #[test]
    fn a_result_goes_over_no_file_that_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let (model, link, folder) = (dir.path().join("m.splug"), dir.path().join("link"), dir.path().join("no/such"));
        std::fs::write(&model, "weights").unwrap();
        std::os::unix::fs::symlink(&model, &link).unwrap();
        let read = [("the artifact", model.as_path())];
        let refused = |path: &Path| output(path, read).map_err(|f| (f.code, f.message));
        for path in [&model, &link] {
            let why = format!("{}: this is also the artifact, and would overwrite it", path.display());
            assert_eq!(refused(path), Err((fail::USAGE, why)));
        }
        assert_eq!(refused(&folder), Err((IO, format!("{}: No such file or directory (os error 2)", folder.display()))));
        assert_eq!((refused(&dir.path().join("t.jsonl")), refused(Path::new("/dev/null"))), (Ok(()), Ok(())));
        assert_eq!(std::fs::read_to_string(&model).unwrap(), "weights");
    }

    #[test]
    fn a_file_is_replaced_whole_or_not_at_all() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        let names = || {
            let mut names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            names
        };
        std::os::unix::fs::symlink("real", at("link")).unwrap();
        std::fs::write(at("real"), "old").unwrap();
        for (path, text) in [(at("new"), "one"), (at("new"), "two"), (at("link"), "through the link")] {
            replaceable(&path).unwrap();
            replace(&path, text).unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
        assert_eq!(std::fs::read_to_string(at("real")).unwrap(), "through the link");
        assert!(at("link").is_symlink());
        assert_eq!(names(), ["link", "new", "real"], "nothing unfinished is left");

        // A folder in the place of the file: it cannot be replaced, and what was written for it goes.
        std::fs::create_dir(at("folder")).unwrap();
        assert!(replace(&at("folder"), "text").is_err() && at("folder").is_dir());
        assert_eq!(names(), ["folder", "link", "new", "real"]);
        let missing = at("missing/file");
        assert_eq!((replaceable(&missing).unwrap_err().kind(), replace(&missing, "text").unwrap_err().kind()), (ErrorKind::NotFound, ErrorKind::NotFound));
    }
}

//! An output file that does not have its final name yet (§8.2 steps 3–6): it is written, sealed and
//! verified as `<output>.tmp.<pid>` in the destination directory, and renamed only then. Until
//! [`Staged::publish`] the file already under the final name is untouched; a `Staged` dropped
//! before that deletes its temporary file, which is as large as the artifact.
//!
//! The process id alone does not make the temporary name unique: two containers on one volume can
//! have the same, and so have two threads. Whoever writes the file therefore holds its lock.
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::FormatError;

#[derive(Debug)]
pub struct Staged {
    tmp: PathBuf,
    output: PathBuf,
    force: bool,
    /// Whether the temporary file is no longer this one's to delete.
    done: bool,
    /// The temporary file, open: its lock lasts until this and the writer's own handle are closed.
    file: File,
}

fn tmp_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_owned();
    s.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(s)
}

/// Whether something has the name `path` that a file could replace: a link too, wherever it leads.
pub(super) fn taken(path: &Path) -> Result<bool, FormatError> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => Err(FormatError::Io(format!("{} is a directory", path.display()))),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(FormatError::io(path.display(), e)),
    }
}

/// Opens the temporary file, empty and locked. What a killed process left under the name is taken
/// over; what another one still writes is not.
fn claim(tmp: &Path) -> Result<File, FormatError> {
    let io = |e: io::Error| FormatError::io(tmp.display(), e);
    for _ in 0..16 {
        // Not truncated yet: until the lock is held, the bytes may be someone else's.
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).custom_flags(libc::O_NOFOLLOW).open(tmp).map_err(io)?;
        if lock(&file, tmp)? {
            file.set_len(0).map_err(io)?;
            return Ok(file);
        }
    }
    Err(FormatError::Io(format!("{}: the name goes to another file each time it is opened", tmp.display())))
}

/// Locks a file that was opened as `tmp`, and says whether it still has that name. Its owner may have published it in
/// between, or deleted it: then it is an artifact that is not ours, or a file that nobody will find.
fn lock(file: &File, tmp: &Path) -> Result<bool, FormatError> {
    let io = |e: io::Error| FormatError::io(tmp.display(), e);
    // SAFETY: `flock` takes no pointers, and the descriptor is open for as long as `file`.
    while unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        match io::Error::last_os_error().kind() {
            io::ErrorKind::WouldBlock => return Err(FormatError::Io(format!("{} is being written by another conversion", tmp.display()))),
            io::ErrorKind::Interrupted => {}
            // A filesystem without locks: the name has to be enough there.
            _ => break,
        }
    }
    let held = file.metadata().map_err(io)?;
    match std::fs::symlink_metadata(tmp) {
        Ok(named) => Ok((named.dev(), named.ino()) == (held.dev(), held.ino())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io(e)),
    }
}

/// Renames `from` to `to` unless something has that name, in one step: between a look at the name
/// and a plain rename another process can take it, and would lose its file.
fn rename_to_free(from: &Path, to: &Path) -> Result<(), FormatError> {
    #[cfg(target_os = "linux")]
    if let (Ok(a), Ok(b)) = (std::ffi::CString::new(from.as_os_str().as_bytes()), std::ffi::CString::new(to.as_os_str().as_bytes())) {
        // SAFETY: both paths are NUL-terminated and live until the call returns.
        let r = unsafe { libc::syscall(libc::SYS_renameat2, libc::AT_FDCWD, a.as_ptr(), libc::AT_FDCWD, b.as_ptr(), libc::RENAME_NOREPLACE) };
        if r == 0 {
            return Ok(());
        }
        if io::Error::last_os_error().kind() == io::ErrorKind::AlreadyExists {
            return Err(exists(to));
        }
        // Not every filesystem has this rename. What else is wrong, the plain one reports below.
    }
    if taken(to)? {
        return Err(exists(to));
    }
    std::fs::rename(from, to).map_err(|e| FormatError::io(to.display(), e))
}

fn exists(output: &Path) -> FormatError {
    FormatError::Io(format!("{} exists (--force replaces it, but not together with --no-verify)", output.display()))
}

/// Whether the failed sync of a directory says something about the disk. A filesystem that cannot
/// sync directories, or a directory that may be written but not read, says nothing.
fn alarming(e: &io::Error) -> bool {
    !matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP | libc::ENOSYS | libc::EACCES | libc::EPERM))
}

impl Staged {
    /// Refuses an `output` that exists, unless it may be replaced. A conversion asks before it reads
    /// anything; [`Staged::publish`] asks again.
    pub fn check_free(output: &Path, replace: bool) -> Result<(), FormatError> {
        if taken(output)? && !replace {
            return Err(exists(output));
        }
        Ok(())
    }

    /// Creates the temporary file for `output`, open for reading and writing.
    pub fn create(output: &Path, force: bool) -> Result<(Staged, File), FormatError> {
        Staged::check_free(output, force)?;
        let tmp = tmp_path(output);
        let staged = Staged { file: claim(&tmp)?, tmp, output: output.to_path_buf(), force, done: false };
        let writer = staged.file.try_clone().map_err(|e| FormatError::io(staged.tmp.display(), e))?;
        Ok((staged, writer))
    }

    /// Where the file is until it is published.
    pub fn path(&self) -> &Path {
        &self.tmp
    }

    /// Gives the file its final name and syncs the directory. Only a file that has `verified`
    /// replaces what has that name, and only with `force`.
    pub fn publish(mut self, verified: bool) -> Result<(), FormatError> {
        // A conversion takes minutes: something else may have taken the name since `create`.
        if self.force && verified {
            std::fs::rename(&self.tmp, &self.output).map_err(|e| FormatError::io(self.output.display(), e))?;
        } else {
            rename_to_free(&self.tmp, &self.output)?;
        }
        self.done = true;
        let dir = self.output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        match File::open(dir).and_then(|d| d.sync_all()) {
            Err(e) if alarming(&e) => Err(FormatError::Io(format!(
                "{} has its name, but a power failure may undo that: {} was not synced: {e}",
                self.output.display(),
                dir.display()
            ))),
            _ => Ok(()),
        }
    }

    /// Leaves the temporary file where it is, unlocked: what a killed process does.
    pub(super) fn leave(mut self) {
        self.done = true;
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }

    #[test]
    fn publish_replaces_the_output_and_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        std::fs::write(&out, b"old").unwrap();
        let (s, mut f) = Staged::create(&out, true).unwrap();
        f.write_all(b"new").unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"old", "the output is untouched until the file is published");
        assert_eq!(s.path().parent(), out.parent(), "a rename needs the same directory");
        s.publish(true).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    #[test]
    fn a_dropped_stage_deletes_its_file_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        std::fs::write(&out, b"old").unwrap();
        let (s, _f) = Staged::create(&out, true).unwrap();
        assert_eq!(names(dir.path()).len(), 2);
        drop(s);
        assert_eq!(names(dir.path()), ["a.splug"]);
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
    }

    #[test]
    fn a_file_that_has_not_verified_replaces_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        std::fs::write(&out, b"old").unwrap();
        let (s, _f) = Staged::create(&out, true).unwrap();
        assert!(matches!(s.publish(false), Err(FormatError::Io(m)) if m.contains("--no-verify")));
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        // A name nobody has is there to be taken.
        std::fs::remove_file(&out).unwrap();
        let (s, _f) = Staged::create(&out, false).unwrap();
        s.publish(false).unwrap();
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    #[test]
    fn without_force_an_existing_output_is_kept_at_both_ends() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        let (s, _f) = Staged::create(&out, false).unwrap();
        // Another process finishes first.
        std::fs::write(&out, b"theirs").unwrap();
        assert!(matches!(s.publish(true), Err(FormatError::Io(m)) if m.contains("--force")));
        assert_eq!(std::fs::read(&out).unwrap(), b"theirs");
        assert_eq!(names(dir.path()), ["a.splug"], "the loser cleans up");
        assert!(matches!(Staged::create(&out, false), Err(FormatError::Io(m)) if m.contains("--force")));
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    fn refusal<T>(r: Result<T, FormatError>) -> String {
        match r {
            Err(FormatError::Io(m)) => m,
            Err(e) => panic!("another kind of error: {e}"),
            Ok(_) => panic!("nothing was refused"),
        }
    }

    #[test]
    fn two_conversions_with_one_process_id_do_not_write_into_one_file() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        let (first, mut f) = Staged::create(&out, true).unwrap();
        f.write_all(b"the first").unwrap();
        assert!(refusal(Staged::create(&out, true)).contains("another conversion"));
        assert_eq!(std::fs::read(first.path()).unwrap(), b"the first", "the second one did not truncate it");
        // The writer may close its own handle: the stage holds the lock too.
        drop(f);
        assert!(refusal(Staged::create(&out, true)).contains("another conversion"));
        first.publish(true).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"the first");
        // Published or dropped, it leaves the name to the next one, whose file is a new one.
        let (second, _f) = Staged::create(&out, true).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"the first");
        drop(second);
        drop(Staged::create(&out, true).unwrap());
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    #[test]
    fn a_file_that_a_killed_process_left_is_taken_over_empty() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        let (s, mut f) = Staged::create(&out, false).unwrap();
        f.write_all(b"half of an artifact").unwrap();
        let tmp = s.path().to_path_buf();
        s.leave();
        drop(f);
        assert_eq!(std::fs::read(&tmp).unwrap(), b"half of an artifact", "left as it was");
        let (s, mut f) = Staged::create(&out, false).unwrap();
        assert_eq!(s.path(), tmp);
        f.write_all(b"new").unwrap();
        s.publish(true).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    /// The rename itself refuses a taken name. A look at the name before a plain rename lets two of
    /// these through now and then, and the file of the first is gone.
    #[test]
    fn of_many_that_take_a_free_name_at_once_exactly_one_gets_it() {
        const EACH: usize = 8;
        let dir = tempfile::tempdir().unwrap();
        for round in 0..200 {
            let to = dir.path().join(format!("{round}.splug"));
            let start = std::sync::Barrier::new(EACH);
            let got: Vec<bool> = std::thread::scope(|s| {
                let runs: Vec<_> = (0..EACH)
                    .map(|i| {
                        let (from, to, start) = (dir.path().join(format!("{round}.{i}")), &to, &start);
                        std::fs::write(&from, [i as u8]).unwrap();
                        s.spawn(move || {
                            start.wait();
                            rename_to_free(&from, to).is_ok()
                        })
                    })
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).collect()
            });
            let winners: Vec<usize> = (0..EACH).filter(|&i| got[i]).collect();
            assert_eq!(winners.len(), 1, "round {round}: {winners:?} all took the name");
            assert_eq!(std::fs::read(&to).unwrap(), [winners[0] as u8]);
        }
    }

    #[test]
    fn a_link_that_leads_nowhere_has_its_name_all_the_same() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        std::os::unix::fs::symlink(dir.path().join("not there"), &out).unwrap();
        assert!(refusal(Staged::check_free(&out, false)).contains("--force"));
        assert!(refusal(Staged::create(&out, false)).contains("--force"));
        assert_eq!(names(dir.path()), ["a.splug"]);
        // With --force the link is replaced, not what it leads to.
        let (s, mut f) = Staged::create(&out, true).unwrap();
        f.write_all(b"new").unwrap();
        s.publish(true).unwrap();
        assert!(!std::fs::symlink_metadata(&out).unwrap().is_symlink());
        assert_eq!(names(dir.path()), ["a.splug"]);
    }

    /// `--force` replaces a file. A directory it cannot, which has to be known before the hour of work.
    #[test]
    fn a_directory_under_the_name_is_refused_before_anything_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        std::fs::create_dir(&out).unwrap();
        assert!(refusal(Staged::check_free(&out, true)).contains("is a directory"));
        assert!(refusal(Staged::create(&out, true)).contains("is a directory"));
        assert_eq!(names(dir.path()), ["a.splug"]);
        // Nor is a name free that cannot be looked at.
        let file = dir.path().join("file");
        std::fs::write(&file, b"").unwrap();
        assert!(refusal(Staged::check_free(&file.join("b.splug"), true)).contains("b.splug"));
    }

    #[test]
    fn a_link_under_the_temporary_name_is_not_written_through() {
        let dir = tempfile::tempdir().unwrap();
        let (out, theirs) = (dir.path().join("a.splug"), dir.path().join("theirs"));
        std::os::unix::fs::symlink(&theirs, tmp_path(&out)).unwrap();
        assert!(refusal(Staged::create(&out, true)).contains("a.splug.tmp."));
        assert!(!theirs.exists(), "a file was made where the link leads");
        std::fs::write(&theirs, b"theirs").unwrap();
        assert!(refusal(Staged::create(&out, true)).contains("a.splug.tmp."));
        assert_eq!(std::fs::read(&theirs).unwrap(), b"theirs");
    }

    /// Who opened the temporary file just before its owner published or deleted it gets the lock on it, and has another
    /// file than the name says. Emptying it would empty an artifact.
    #[test]
    fn a_file_that_has_lost_its_name_is_nobody_s_to_write() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.splug");
        for publish in [true, false] {
            let (staged, mut f) = Staged::create(&out, true).unwrap();
            f.write_all(b"an artifact").unwrap();
            drop(f);
            let tmp = staged.path().to_path_buf();
            let early = OpenOptions::new().write(true).open(&tmp).unwrap();
            assert!(refusal(lock(&early, &tmp)).contains("another conversion"));
            if publish {
                staged.publish(true).unwrap();
            } else {
                drop(staged);
            }
            assert_eq!(lock(&early, &tmp), Ok(false), "nothing has the name");
            let (_next, _f) = Staged::create(&out, true).unwrap();
            assert_eq!(lock(&early, &tmp), Ok(false), "another file has the name");
        }
        assert_eq!(std::fs::read(&out).unwrap(), b"an artifact");
    }

    #[test]
    fn a_directory_that_cannot_be_synced_is_no_alarm_and_a_failing_disk_is() {
        for quiet in [libc::EINVAL, libc::ENOTSUP, libc::ENOSYS, libc::EACCES, libc::EPERM] {
            assert!(!alarming(&io::Error::from_raw_os_error(quiet)), "{quiet}");
        }
        for loud in [libc::EIO, libc::ENOSPC, libc::EDQUOT, libc::EMFILE] {
            assert!(alarming(&io::Error::from_raw_os_error(loud)), "{loud}");
        }
    }
}

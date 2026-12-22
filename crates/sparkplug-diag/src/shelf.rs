//! The directory with the last bundles.
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering::SeqCst};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use crate::{write, Meta, Part, Redactor};

pub(crate) const PREFIX: &str = "sparkplug-bundle-";
pub(crate) const SUFFIX: &str = ".tar.gz";
/// A file that is being written. `ls` does not show it.
const UNFINISHED: &str = ".sparkplug-bundle-";
/// After this time nobody writes to an unfinished file any more: its server was killed.
const FORGOTTEN: Duration = Duration::from_secs(60);
/// How long a rename may take that has begun when the deadline comes.
const RENAME: Duration = Duration::from_millis(100);

/// Keeps the newest bundles in a directory. A bundle is there as a whole or not at all, and a disk that does
/// not answer holds up nobody for longer than the deadline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shelf {
    pub dir: PathBuf,
    /// How many stay, one at least.
    pub keep: usize,
}

/// Who has the last word about the unfinished file.
const WRITING: u8 = 0;
const DONE: u8 = 1;
const GIVEN_UP: u8 = 2;

impl Shelf {
    /// The newest five in `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Shelf {
        Shelf { dir: dir.into(), keep: 5 }
    }

    /// The directory of a server: `bundles` in the state directory that systemd gives it, else in
    /// `~/.local/state/sparkplug`. `None` without either. Not `/tmp`: the unit has one of its own that goes
    /// with it.
    pub fn default_dir() -> Option<PathBuf> {
        dir_of(std::env::var_os("STATE_DIRECTORY"), std::env::var_os("HOME"))
    }

    /// Writes a bundle and takes the oldest ones away. `None` if that failed or the deadline came first: the
    /// log says why, and nothing is left behind.
    ///
    /// The caller waits, so call it where that is allowed.
    pub fn put(&self, parts: Vec<Part>, meta: &Meta, redactor: &Redactor, deadline: Instant) -> Option<PathBuf> {
        match self.try_put(parts, meta, redactor, deadline) {
            Ok(path) => {
                tracing::info!(bundle = %path.display(), "wrote a diagnostic bundle: read it with `sparkplug doctor --bundle FILE`");
                Some(path)
            }
            Err(e) => {
                tracing::warn!(dir = %self.dir.display(), error = %e, "no diagnostic bundle was written");
                None
            }
        }
    }

    fn try_put(&self, parts: Vec<Part>, meta: &Meta, redactor: &Redactor, deadline: Instant) -> io::Result<PathBuf> {
        static N: AtomicU32 = AtomicU32::new(0);
        let too_late = || io::Error::new(io::ErrorKind::TimedOut, "the time for it is over");
        if Instant::now() >= deadline {
            return Err(too_late());
        }
        // For the user alone: it is all about their server.
        DirBuilder::new().recursive(true).mode(0o700).create(&self.dir)?;
        let unfinished = self.dir.join(format!("{UNFINISHED}{}-{}", std::process::id(), N.fetch_add(1, SeqCst)));
        let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&unfinished)?;

        let state = Arc::new(AtomicU8::new(WRITING));
        let (tx, rx) = mpsc::channel();
        let job = Job { shelf: self.clone(), unfinished: unfinished.clone(), file, state: state.clone() };
        let (meta, redactor) = (meta.clone(), redactor.clone());
        let work = move || job.run(&parts, &meta, &redactor, &tx);
        if let Err(e) = std::thread::Builder::new().name("sparkplug-bundle".into()).spawn(work) {
            let _ = fs::remove_file(&unfinished);
            return Err(e);
        }
        let left = || deadline.saturating_duration_since(Instant::now());
        let mut done = rx.recv_timeout(left());
        if done.is_err() {
            if state.compare_exchange(WRITING, GIVEN_UP, SeqCst, SeqCst).is_ok() {
                // Here and not in the thread, which may be stuck and end with the process.
                let _ = fs::remove_file(&unfinished);
            } else {
                done = rx.recv_timeout(RENAME);
            }
        }
        let path = match done {
            Ok(result) => result?,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(too_late()),
            // A thread that panics drops its end of the channel.
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(io::Error::other("the thread that wrote it panicked")),
        };
        // The bundle is there. While there is time, wait for the clearing up behind it, which ends the channel.
        let _ = rx.recv_timeout(left());
        Ok(path)
    }

    /// Bundles beyond the newest, and what servers left that were killed while they wrote.
    fn clear(&self, new: &Path) {
        let Ok(dir) = fs::read_dir(&self.dir) else { return };
        let mut bundles = vec![];
        for entry in dir.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with(PREFIX) && name.ends_with(SUFFIX) {
                bundles.push(entry.path());
            } else if name.starts_with(UNFINISHED) {
                let age = entry.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
                if age.is_some_and(|a| a > FORGOTTEN) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        // The clock may have been set back: whatever its name says, the new one stays.
        bundles.retain(|p| p != new);
        bundles.sort();
        let surplus = (bundles.len() + 1).saturating_sub(self.keep.max(1));
        for old in &bundles[..surplus.min(bundles.len())] {
            let _ = fs::remove_file(old);
        }
    }
}

fn dir_of(state: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let set = |v: Option<std::ffi::OsString>| v.filter(|v| !v.is_empty());
    // A unit may have several, with a colon between them.
    let state = set(state).map(|v| std::env::split_paths(&v).next().unwrap_or_default().join("bundles"));
    state.or_else(|| Some(PathBuf::from(set(home)?).join(".local/state/sparkplug/bundles"))).filter(|d| d.is_absolute())
}

/// The part that may take its time.
struct Job {
    shelf: Shelf,
    unfinished: PathBuf,
    file: File,
    state: Arc<AtomicU8>,
}

impl Job {
    fn run(self, parts: &[Part], meta: &Meta, redactor: &Redactor, tx: &mpsc::Sender<io::Result<PathBuf>>) {
        let written = self.write(parts, meta, redactor);
        if self.state.compare_exchange(WRITING, DONE, SeqCst, SeqCst).is_err() {
            // Nobody waits any more, and the file is gone.
            return;
        }
        let path = self.free_name(meta);
        match written.and_then(|()| fs::rename(&self.unfinished, &path)) {
            Ok(()) => {
                let _ = tx.send(Ok(path.clone()));
                // The name as well has to outlive a loss of power.
                let _ = File::open(&self.shelf.dir).and_then(|d| d.sync_all());
                self.shelf.clear(&path);
            }
            Err(e) => {
                let _ = fs::remove_file(&self.unfinished);
                let _ = tx.send(Err(e));
            }
        }
    }

    fn write(&self, parts: &[Part], meta: &Meta, redactor: &Redactor) -> io::Result<()> {
        let mut out = BufWriter::with_capacity(1 << 18, Until { file: &self.file, state: &self.state });
        write(parts, meta, redactor, &mut out)?;
        out.flush()?;
        self.file.sync_all()
    }

    /// Two in the same millisecond, and the second one gets a number.
    fn free_name(&self, meta: &Meta) -> PathBuf {
        let name = meta.file_name();
        let stem = name.trim_end_matches(SUFFIX);
        let names = std::iter::once(name.clone()).chain((2..100).map(|n| format!("{stem}-{n}{SUFFIX}")));
        names.map(|n| self.shelf.dir.join(n)).find(|p| fs::symlink_metadata(p).is_err()).unwrap_or_else(|| self.shelf.dir.join(&name))
    }
}

/// The file for as long as somebody waits for it.
struct Until<'a> {
    file: &'a File,
    state: &'a AtomicU8,
}

impl Write for Until<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.state.load(SeqCst) == GIVEN_UP {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.file.write(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_directory_is_that_of_the_unit_or_below_the_home() {
        let dir = |state: Option<&str>, home: Option<&str>| dir_of(state.map(Into::into), home.map(Into::into));
        assert_eq!(dir(Some("/var/lib/sparkplug"), Some("/home/x")), Some("/var/lib/sparkplug/bundles".into()));
        assert_eq!(dir(Some("/var/lib/a:/var/lib/b"), None), Some("/var/lib/a/bundles".into()));
        assert_eq!(dir(None, Some("/home/x")), Some("/home/x/.local/state/sparkplug/bundles".into()));
        assert_eq!(dir(Some(""), Some("/home/x")), Some("/home/x/.local/state/sparkplug/bundles".into()));
        assert_eq!((dir(None, None), dir(None, Some("")), dir(Some("relative"), None)), (None, None, None));
    }
}

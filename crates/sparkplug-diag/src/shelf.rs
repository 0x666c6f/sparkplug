//! The directory with the last bundles.
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering::SeqCst};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant, SystemTime};

use crate::{write, Meta, Part, Redactor};

pub(crate) const PREFIX: &str = "sparkplug-bundle-";
pub(crate) const SUFFIX: &str = ".tar.gz";
/// A file that is being written. `ls` does not show it.
const UNFINISHED: &str = ".sparkplug-bundle-";
/// After this time nobody writes to an unfinished file any more: its server was killed.
const FORGOTTEN: Duration = Duration::from_secs(60);
/// How long the end of it may take when the deadline has come: a new name, or taking an unfinished file away.
const GRACE: Duration = Duration::from_millis(100);

/// Keeps the newest bundles in a directory. A bundle is there as a whole or not at all, and a disk that does
/// not answer holds nobody up beyond the deadline and a tenth of a second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shelf {
    pub dir: PathBuf,
    /// How many stay, one at least.
    pub keep: usize,
}

/// How far a bundle is. There is no unfinished file yet,
const BEGUN: u8 = 0;
/// there is one,
const OPEN: u8 = 1;
/// or it is whole and gets its name. Until then the caller may say that it does not wait any more.
const DONE: u8 = 2;
const GIVEN_UP: u8 = 3;

impl Shelf {
    /// How long a server waits for its bundle after a fault: the deadline of [`Shelf::put`], from the fault on. It is more
    /// than the 2 s in which the connections close, as the disk may be busy. Beside builds, 15 of 60 bundles of 3 MB took
    /// longer than those, the longest 5.7 s `[MEASURED-CPU]`. Nobody waits longer than the disk needs. The process ends
    /// 10 s after a fault, so what else has to be done by then goes beside it and not behind it.
    pub const FAULT_GRACE: Duration = Duration::from_secs(6);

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
    /// The caller waits, so call it where that is allowed: after a fault for [`Shelf::FAULT_GRACE`] at most.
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
        // The time as well: in a container every server is process 1, and one that was killed may have left a file.
        let unfinished = format!("{UNFINISHED}{}-{}-{}", meta.created_unix_ms, std::process::id(), N.fetch_add(1, SeqCst));
        let unfinished = self.dir.join(unfinished);
        let state = Arc::new(AtomicU8::new(BEGUN));
        let (tx, rx) = mpsc::channel();
        let job = Job { shelf: self.clone(), unfinished: unfinished.clone(), state: state.clone() };
        let (meta, redactor) = (meta.clone(), redactor.clone());
        // The thread of the caller never touches the disk.
        thread(move || job.run(&parts, &meta, &redactor, &tx))?;
        let left = || deadline.saturating_duration_since(Instant::now());
        let mut done = rx.recv_timeout(left());
        if done.is_err() {
            // The other thread goes from BEGUN to OPEN to DONE, and never back.
            let give_up = |from| state.compare_exchange(from, GIVEN_UP, SeqCst, SeqCst);
            match give_up(BEGUN).or_else(|_| give_up(OPEN)) {
                // Should it still come to have a file, it takes that away itself, and ends the channel.
                Ok(BEGUN) => drop(rx.recv_timeout(GRACE)),
                // Not left to the thread that writes: it may be stuck, and end with the process.
                Ok(_) => briefly(move || drop(fs::remove_file(unfinished))),
                Err(_) => done = rx.recv_timeout(GRACE),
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
            if let Some((time, n)) = order(name) {
                bundles.push((time.to_string(), n, entry.path()));
            } else if name.strip_prefix(UNFINISHED).is_some_and(|numbers| numbers.bytes().all(|b| b.is_ascii_digit() || b == b'-')) {
                // One from the future is as old: the clock was set back after it.
                let age = |t: SystemTime| t.elapsed().unwrap_or_else(|ahead| ahead.duration());
                if entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| age(t) > FORGOTTEN) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        // The clock may have been set back: whatever its name says, the new one stays.
        bundles.retain(|(.., path)| path != new);
        bundles.sort();
        let surplus = (bundles.len() + 1).saturating_sub(self.keep.max(1));
        for (.., old) in &bundles[..surplus.min(bundles.len())] {
            let _ = fs::remove_file(old);
        }
    }
}

/// The time in the name of a bundle, and its number among those of the same millisecond. `None` for whatever else somebody keeps in the
/// directory, a bundle that they have renamed too: it is not the shelf's to take away.
fn order(name: &str) -> Option<(&str, u32)> {
    let (time, rest) = name.strip_prefix(PREFIX)?.strip_suffix(SUFFIX)?.split_once('-')?;
    let (commit, n) = rest.split_once('-').map_or(Some((rest, 1)), |(commit, n)| Some((commit, n.parse().ok()?)))?;
    // As `utc` writes it.
    let same = |(b, form): (u8, u8)| if form == b'0' { b.is_ascii_digit() } else { b == form };
    let is_time = time.len() == 20 && time.bytes().zip(*b"00000000T000000.000Z").all(same);
    (is_time && !commit.is_empty() && commit.bytes().all(|b| b.is_ascii_alphanumeric())).then_some((time, n))
}

fn thread(work: impl FnOnce() + Send + 'static) -> io::Result<()> {
    std::thread::Builder::new().name("sparkplug-bundle".into()).spawn(work).map(drop)
}

/// Does something on a disk that may not answer.
fn briefly(work: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel::<()>();
    let work = move || {
        work();
        drop(tx);
    };
    if thread(work).is_ok() {
        let _ = rx.recv_timeout(GRACE);
    }
}

fn dir_of(state: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    // Where a server is started must not decide where its bundles are. A unit may have several, with a colon between them.
    let state = state.and_then(|v| std::env::split_paths(&v).find(|d| d.is_absolute()));
    let home = || home.map(PathBuf::from).filter(|d| d.is_absolute());
    state.map(|d| d.join("bundles")).or_else(|| Some(home()?.join(".local/state/sparkplug/bundles")))
}

/// The part that may take its time.
struct Job {
    shelf: Shelf,
    unfinished: PathBuf,
    state: Arc<AtomicU8>,
}

impl Job {
    fn run(self, parts: &[Part], meta: &Meta, redactor: &Redactor, tx: &mpsc::Sender<io::Result<PathBuf>>) {
        let written = self.write(parts, meta, redactor);
        if self.state.swap(DONE, SeqCst) == GIVEN_UP {
            // Nobody waits any more.
            let _ = fs::remove_file(&self.unfinished);
            return;
        }
        match written.and_then(|()| self.give_name(meta, |from, to| fs::hard_link(from, to))) {
            Ok(path) => {
                let _ = tx.send(Ok(path.clone()));
                // Its first name, unless that has become the other.
                let _ = fs::remove_file(&self.unfinished);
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
        // For the user alone: it is all about their server.
        DirBuilder::new().recursive(true).mode(0o700).create(&self.shelf.dir)?;
        let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&self.unfinished)?;
        if self.state.compare_exchange(BEGUN, OPEN, SeqCst, SeqCst).is_err() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let mut out = BufWriter::with_capacity(1 << 18, Until { file: &file, state: &self.state });
        write(parts, meta, redactor, &mut out)?;
        out.flush()?;
        file.sync_all()
    }

    /// Two in the same millisecond, and the second one gets a number. A `link` fails where there is a file already, and a rename
    /// would replace it: another thread or another server may be about to take the same name.
    fn give_name(&self, meta: &Meta, link: impl Fn(&Path, &Path) -> io::Result<()>) -> io::Result<PathBuf> {
        let name = meta.file_name();
        let stem = name.trim_end_matches(SUFFIX);
        let names = std::iter::once(name.clone()).chain((2..100).map(|n| format!("{stem}-{n}{SUFFIX}")));
        for path in names.map(|n| self.shelf.dir.join(n)) {
            match link(&self.unfinished, &path) {
                Ok(()) => return Ok(path),
                Err(_) if fs::symlink_metadata(&path).is_ok() => {}
                // Not every file system has links.
                Err(_) => return fs::rename(&self.unfinished, &path).map(|()| path),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("there are 99 of the name {name}")))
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
    fn what_hangs_is_not_waited_for() {
        let begin = Instant::now();
        briefly(|| loop {
            std::thread::park();
        });
        assert!((GRACE..Duration::from_secs(30)).contains(&begin.elapsed()), "{:?}", begin.elapsed());
        // And what ends is over before it goes on. On a busy machine a thread may come late, but not every time.
        let in_time = |_| {
            let done = Arc::new(AtomicU8::new(0));
            let at_work = done.clone();
            briefly(move || at_work.store(1, SeqCst));
            done.load(SeqCst) == 1
        };
        assert!((0..100).any(in_time));
    }

    /// Where there are links, and where a file can only be moved.
    #[test]
    fn a_bundle_never_takes_the_name_of_another() {
        let none = |_: &Path, _: &Path| Err(io::ErrorKind::Unsupported.into());
        for links in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let meta = Meta { reason: crate::Reason::Asked, version: "0.1.0".into(), git_sha: "6d795e7".into(), created_unix_ms: 5 };
            let names: Vec<io::Result<String>> = (0..100)
                .map(|i| {
                    let unfinished = dir.path().join(format!("{UNFINISHED}{i}"));
                    fs::write(&unfinished, i.to_string()).unwrap();
                    let job = Job { shelf: Shelf::new(dir.path()), unfinished, state: Arc::default() };
                    let path = if links { job.give_name(&meta, |a, b| fs::hard_link(a, b)) } else { job.give_name(&meta, none) }?;
                    assert_eq!(fs::read_to_string(&path).unwrap(), i.to_string());
                    Ok(path.file_name().unwrap().to_str().unwrap().to_string())
                })
                .collect();
            let name = |more: &str| format!("sparkplug-bundle-19700101T000000.005Z-6d795e7{more}.tar.gz");
            assert_eq!([0, 1, 98].map(|i| names[i].as_ref().unwrap().clone()), [name(""), name("-2"), name("-99")]);
            assert_eq!(names[99].as_ref().unwrap_err().kind(), io::ErrorKind::AlreadyExists);
            assert_eq!(fs::read_to_string(dir.path().join(name(""))).unwrap(), "0", "the first one is still there");
        }
    }

    #[test]
    fn a_fault_leaves_time_for_a_busy_disk_and_the_process_still_ends_in_time() {
        assert_eq!(Shelf::FAULT_GRACE, Duration::from_secs(6));
        // The longest of 60 bundles beside builds, and `FAULT_EXIT` of `sparkplug serve`.
        let (longest, end) = (Duration::from_millis(5700), Duration::from_secs(10));
        assert!(longest < Shelf::FAULT_GRACE && Shelf::FAULT_GRACE + GRACE < end);
    }

    #[test]
    fn the_directory_is_that_of_the_unit_or_below_the_home() {
        let dir = |state: Option<&str>, home: Option<&str>| dir_of(state.map(Into::into), home.map(Into::into));
        assert_eq!(dir(Some("/var/lib/sparkplug"), Some("/home/x")), Some("/var/lib/sparkplug/bundles".into()));
        assert_eq!(dir(Some("/var/lib/a:/var/lib/b"), None), Some("/var/lib/a/bundles".into()));
        assert_eq!(dir(None, Some("/home/x")), Some("/home/x/.local/state/sparkplug/bundles".into()));
        assert_eq!(dir(Some(""), Some("/home/x")), Some("/home/x/.local/state/sparkplug/bundles".into()));
        assert_eq!((dir(None, None), dir(None, Some("")), dir(Some("relative"), None)), (None, None, None));
        // One that depends on where the server was started is none, and the next one counts.
        let of_the_home = dir(None, Some("/srv/x"));
        assert_eq!((dir(Some("relative"), Some("/srv/x")), dir(Some(":"), Some("/srv/x"))), (of_the_home.clone(), of_the_home));
        assert_eq!(dir(Some("relative:/var/lib/b"), Some("relative")), Some("/var/lib/b/bundles".into()));
        assert_eq!(dir(None, Some("relative")), None);
    }

    #[test]
    fn only_what_has_the_name_of_a_bundle_is_one() {
        let of = |ms: u64, sha: &str| Meta { reason: crate::Reason::Asked, version: "0.1.0".into(), git_sha: sha.into(), created_unix_ms: ms }.file_name();
        assert_eq!(order(&of(5, "6d795e7")), Some(("19700101T000000.005Z", 1)));
        assert_eq!(order(&of(u64::MAX, "../")), Some(("99991231T235959.999Z", 1)));
        assert_eq!(order("sparkplug-bundle-19700101T000000.005Z-6d795e7-99.tar.gz"), Some(("19700101T000000.005Z", 99)));
        for name in [
            "sparkplug-bundle-mine.tar.gz",
            "sparkplug-bundle-.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z-.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z-6d795e7-before.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z-6d795e7-2-3.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z-6d795e7 (1).tar.gz",
            "sparkplug-bundle-19700101t000000.005Z-6d795e7.tar.gz",
            "sparkplug-bundle-1970-01-01T00:00:00.005Z-6d795e7.tar.gz",
            "sparkplug-bundle-19700101T000000.005Z-6d795e7.tar",
            "sparkplug-bundle-1970010éT00000.005Z-6d795e7.tar.gz",
            "copy of sparkplug-bundle-19700101T000000.005Z-6d795e7.tar.gz",
        ] {
            assert_eq!(order(name), None, "{name}");
        }
    }
}

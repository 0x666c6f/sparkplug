//! An output file that does not have its final name yet (§8.2 steps 3–6): it is written, sealed and
//! verified as `<output>.tmp.<pid>` in the destination directory, and renamed only then. Until
//! [`Staged::publish`] the file already under the final name is untouched; a `Staged` dropped
//! before that deletes its temporary file, which is as large as the artifact.
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::FormatError;

#[derive(Debug)]
pub struct Staged {
    tmp: PathBuf,
    output: PathBuf,
    force: bool,
    published: bool,
}

fn tmp_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_owned();
    s.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(s)
}

impl Staged {
    /// Refuses an `output` that exists, unless it may be replaced. A conversion asks before it reads
    /// anything; [`Staged::publish`] asks again.
    pub fn check_free(output: &Path, replace: bool) -> Result<(), FormatError> {
        if output.exists() && !replace {
            return Err(FormatError::Io(format!("{} exists (--force replaces it, but not together with --no-verify)", output.display())));
        }
        Ok(())
    }

    /// Creates the temporary file for `output`, open for reading and writing.
    pub fn create(output: &Path, force: bool) -> Result<(Staged, File), FormatError> {
        Staged::check_free(output, force)?;
        let tmp = tmp_path(output);
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tmp).map_err(|e| FormatError::io(tmp.display(), e))?;
        Ok((Staged { tmp, output: output.to_path_buf(), force, published: false }, file))
    }

    /// Where the file is until it is published.
    pub fn path(&self) -> &Path {
        &self.tmp
    }

    /// Gives the file its final name and syncs the directory. Only a file that has `verified`
    /// replaces what has that name, and only with `force`.
    pub fn publish(mut self, verified: bool) -> Result<(), FormatError> {
        // A conversion takes minutes: something else may have taken the name since `create`.
        Staged::check_free(&self.output, self.force && verified)?;
        std::fs::rename(&self.tmp, &self.output).map_err(|e| FormatError::io(self.output.display(), e))?;
        self.published = true;
        let dir = self.output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.published {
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
}

//! One file with what a person needs to understand a problem of a sparkplug server:
//! `sparkplug-bundle-<utc>-<commit>.tar.gz`. `tar -xzf` opens it, and so does [`read()`].
//!
//! - The server collects [`Part`]s: [`trace`], [`host_parts`], the answers of `/v1/telemetry/*`, the text of
//!   `/metrics`, its settings, the report of `sparkplug doctor`, and after a fault [`fault`].
//! - [`write()`] packs them. A [`Redactor`] goes over every part first, so that nothing private is in the file:
//!   no key, no home directory, no name of the host, no IP address and no text of a request.
//! - A [`Shelf`] keeps the last ones on disk, for a server that puts one there by itself when its engine fails.
//!   `sparkplug serve` does not do that yet: with `--dashboard` it makes one when it is asked, at `/debug/bundle`.
//! - [`examine()`] says what is wrong in a bundle, and [`Report`] is all of it for `sparkplug doctor --bundle`.
//!
//! `tests/after_a_fault.rs` does all of that in the order in which a server does it.
//!
//! Nothing here runs in the engine's thread, and nothing here panics on a file that somebody else made.
#![forbid(unsafe_code)]

mod examine;
mod gzip;
mod host;
mod panics;
mod read;
mod redact;
mod report;
mod shelf;
mod spans;
mod tar;

use std::io::{self, Write};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use examine::{examine, Finding, Severity};
pub use host::host_parts;
pub use panics::{count_panics, panics, PanicNote, Panics, Where};
pub use read::{read, Bundle, FileEntry, Manifest, ReadError};
pub use redact::Redactor;
pub use report::{Report, StepRow};
pub use shelf::Shelf;
pub use spans::{fault, trace};

/// The files of a bundle that [`examine()`] knows. A bundle may lack any of them and have others.
pub mod part {
    /// What `sparkplug doctor --json` prints on the server's machine.
    pub const DOCTOR: &str = "doctor.json";
    /// The last spans, in the format of `--trace-out`: [`crate::trace`].
    pub const TRACE: &str = "trace.jsonl";
    /// The text of `/metrics`.
    pub const METRICS: &str = "metrics.prom";
    /// The answer of `/v1/telemetry/snapshot`.
    pub const SNAPSHOT: &str = "snapshot.json";
    /// The answer of `/v1/telemetry/history`.
    pub const HISTORY: &str = "history.json";
    /// The settings in force.
    pub const CONFIG: &str = "config.json";
    /// What happened when the engine failed: [`crate::fault`].
    pub const FAULT: &str = "fault.json";
    /// `/proc/meminfo`, of [`crate::host_parts`].
    pub const MEMINFO: &str = "host/meminfo";
}

/// The first file of every bundle, which names the others.
const MANIFEST: &str = "manifest.json";
/// Version 1 of the format.
const FORMAT: &str = "sparkplug-bundle/1";

/// What a bundle may hold. A usual one has 3 MB in a dozen files.
const MAX_FILES: usize = 64;
const MAX_FILE_BYTES: u64 = 32 << 20;
const MAX_BYTES: u64 = 64 << 20;
const MAX_MANIFEST_BYTES: u64 = 64 << 10;
/// What the manifest has of the engine's error, in characters. All of it is in `fault.json`.
const MAX_MESSAGE: usize = 4096;

/// One file of a bundle. The path is relative, of at most 100 letters, digits, `.`, `_`, `-` and `/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub path: &'static str,
    pub bytes: Vec<u8>,
}

/// Why there is a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reason {
    /// Somebody asked for it.
    Asked,
    /// The engine has failed, with this error.
    Fault { message: String },
}

/// What a bundle says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    pub reason: Reason,
    /// Of sparkplug.
    pub version: String,
    /// The commit it was built from.
    pub git_sha: String,
    pub created_unix_ms: u64,
}

impl Meta {
    /// For a bundle that is made now.
    pub fn now(reason: Reason, version: impl Into<String>, git_sha: impl Into<String>) -> Meta {
        Meta { reason, version: version.into(), git_sha: git_sha.into(), created_unix_ms: unix_time().as_millis() as u64 }
    }

    /// `sparkplug-bundle-20261222T084500.123Z-6d795e7.tar.gz`. In the order of their names, files are in the
    /// order of their time.
    pub fn file_name(&self) -> String {
        let commit: String = self.git_sha.chars().filter(char::is_ascii_alphanumeric).take(40).collect();
        format!("{}{}-{}{}", shelf::PREFIX, utc(self.created_unix_ms, ""), if commit.is_empty() { "unknown" } else { &commit }, shelf::SUFFIX)
    }

    /// The manifest, written by hand so that it begins with what it is and has a line for each file.
    fn manifest(&self, message: &str, files: &[(&str, &[u8])]) -> String {
        let quoted = |s: &str| serde_json::Value::from(s).to_string();
        let message: String = message.chars().take(MAX_MESSAGE).collect();
        let reason = match self.reason {
            Reason::Asked => "\"asked\"".into(),
            Reason::Fault { .. } => format!("{{\"fault\":{{\"message\":{}}}}}", quoted(&message)),
        };
        let files: Vec<String> = files
            .iter()
            .map(|(path, bytes)| format!("\n  {{\"path\":{},\"bytes\":{},\"crc32\":\"{:08x}\"}}", quoted(path), bytes.len(), gzip::crc32(bytes)))
            .collect();
        format!(
            "{{\"format\":\"{FORMAT}\",\"created_unix_ms\":{},\"reason\":{reason},\"version\":{},\"git_sha\":{},\"files\":[{}]}}\n",
            self.created_unix_ms,
            quoted(&self.version),
            quoted(&self.git_sha),
            files.join(",")
        )
    }
}

/// What the clock of the machine says.
fn unix_time() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

/// `20261222T084500.123Z`, or with `-` as `dash` and `:` between the hours `2026-12-22T08:45:00.123Z`.
fn utc(unix_ms: u64, dash: &str) -> String {
    // The end of the year 9999: a bundle from somewhere else may have any number here.
    let ms = unix_ms.min(253_402_300_799_999);
    let (days, s) = (ms / 86_400_000, ms / 1000 % 86_400);
    // Days since 1 March of the year 0, in the calendar of today. Every 400 years have 146,097 of them.
    let z = days + 719_468;
    let day = z % 146_097;
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let (d, m) = (day - (153 * month + 2) / 5 + 1, if month < 10 { month + 3 } else { month - 9 });
    let y = z / 146_097 * 400 + year + (m <= 2) as u64;
    let colon = if dash.is_empty() { "" } else { ":" };
    format!("{y:04}{dash}{m:02}{dash}{d:02}T{:02}{colon}{:02}{colon}{:02}.{:03}Z", s / 3600, s / 60 % 60, s % 60, ms % 1000)
}

/// Refuses files that no reader would take.
fn check(files: &[(&str, &[u8])]) -> io::Result<()> {
    let twice = |i: usize, path: &str| files[..i].iter().any(|(p, _)| *p == path);
    let wrong = |i: usize, path: &str, bytes: &[u8]| !tar::is_path(path) || path == MANIFEST || twice(i, path) || bytes.len() as u64 > MAX_FILE_BYTES;
    let why = match files.iter().enumerate().find(|(i, (path, bytes))| wrong(*i, path, bytes)) {
        Some((_, (path, bytes))) => format!("a bundle cannot hold {path:?} of {} bytes", bytes.len()),
        None if files.len() > MAX_FILES => format!("a bundle holds at most {MAX_FILES} files"),
        None if files.iter().map(|(_, bytes)| bytes.len() as u64).sum::<u64>() > MAX_BYTES => format!("a bundle holds at most {MAX_BYTES} bytes"),
        None => return Ok(()),
    };
    Err(io::Error::new(io::ErrorKind::InvalidInput, why))
}

/// Writes a bundle: the manifest, then the parts in their order, without what is private.
///
/// `InvalidInput` is for parts that no reader would take: a path twice or outside of the archive, or too much
/// of anything.
pub fn write(parts: &[Part], meta: &Meta, redactor: &Redactor, out: &mut impl Write) -> io::Result<()> {
    let given: Vec<(&str, &[u8])> = parts.iter().map(|p| (p.path, p.bytes.as_slice())).collect();
    check(&given)?;
    // The error of the engine may say as much as any part.
    let message = match &meta.reason {
        Reason::Fault { message } => message.as_bytes(),
        Reason::Asked => b"",
    };
    let raw: Vec<&[u8]> = given.iter().map(|(_, bytes)| *bytes).chain([message]).collect();
    let mut clean = redactor.clean(&raw);
    let message = clean.pop().unwrap_or_default();
    let files: Vec<(&str, &[u8])> = parts.iter().zip(&clean).map(|(p, bytes)| (p.path, &**bytes)).collect();
    // What stands in place of a value may be longer than the value was.
    check(&files)?;
    let manifest = meta.manifest(&String::from_utf8_lossy(&message), &files);
    if manifest.len() as u64 > MAX_MANIFEST_BYTES {
        let why = format!("a bundle cannot hold {MANIFEST:?} of {} bytes", manifest.len());
        return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
    }

    let unix_s = meta.created_unix_ms / 1000;
    let mut gz = gzip::Writer::new(out)?;
    tar::put(&mut gz, MANIFEST, manifest.as_bytes(), unix_s)?;
    for (path, bytes) in files {
        tar::put(&mut gz, path, bytes, unix_s)?;
    }
    tar::finish(&mut gz)?;
    gz.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_written_as_a_date() {
        // From `date -u -d @…`.
        for (ms, short, long) in [
            (0, "19700101T000000.000Z", "1970-01-01T00:00:00.000Z"),
            (951_782_399_999, "20000228T235959.999Z", "2000-02-28T23:59:59.999Z"),
            (951_782_400_000, "20000229T000000.000Z", "2000-02-29T00:00:00.000Z"),
            (951_868_800_001, "20000301T000000.001Z", "2000-03-01T00:00:00.001Z"),
            (1_797_926_400_123, "20261222T080000.123Z", "2026-12-22T08:00:00.123Z"),
            (4_107_542_399_000, "21000228T235959.000Z", "2100-02-28T23:59:59.000Z"),
            (4_107_542_400_000, "21000301T000000.000Z", "2100-03-01T00:00:00.000Z"),
            (u64::MAX, "99991231T235959.999Z", "9999-12-31T23:59:59.999Z"),
        ] {
            assert_eq!((utc(ms, "").as_str(), utc(ms, "-").as_str()), (short, long), "{ms}");
        }
    }

    #[test]
    fn a_file_name_has_the_time_and_the_commit() {
        let name = |sha: &str| Meta { reason: Reason::Asked, version: "0.1.0".into(), git_sha: sha.into(), created_unix_ms: 1_797_926_400_123 }.file_name();
        assert_eq!(name("6d795e7"), "sparkplug-bundle-20261222T080000.123Z-6d795e7.tar.gz");
        assert_eq!(name(""), "sparkplug-bundle-20261222T080000.123Z-unknown.tar.gz");
        assert_eq!(name("../../x y"), "sparkplug-bundle-20261222T080000.123Z-xy.tar.gz");
    }
}

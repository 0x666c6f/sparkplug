//! Opens a bundle again. It may come from anybody, so every length is checked before there is memory for it,
//! and a file that is not exactly what [`crate::write`] makes is refused with a word on why.
use std::collections::HashSet;
use std::io::{self, Read};

use serde_json::Value;

use crate::{gzip, tar, Reason, FORMAT, MANIFEST, MAX_BYTES, MAX_FILES, MAX_FILE_BYTES, MAX_MANIFEST_BYTES};

/// Why there is no bundle to look at.
#[derive(Debug)]
pub enum ReadError {
    /// The file could not be read.
    Io(io::Error),
    /// It is something else, or of a later version.
    NotABundle(String),
    /// It is cut off or changed.
    Damaged(String),
    /// It holds more than a bundle may.
    TooLarge(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(e) => write!(f, "cannot read it: {e}"),
            ReadError::NotABundle(why) => write!(f, "not a bundle of sparkplug: {why}"),
            ReadError::Damaged(why) => write!(f, "damaged: {why}"),
            ReadError::TooLarge(why) => write!(f, "too large: {why}"),
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReadError::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// What a bundle says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub reason: Reason,
    pub version: String,
    pub git_sha: String,
    pub created_unix_ms: u64,
    /// The files in their order in the archive.
    pub files: Vec<FileEntry>,
}

/// A line of the manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEntry {
    pub path: String,
    pub bytes: u64,
    pub crc32: u32,
}

/// A bundle in memory. Its files are what the manifest says they are.
#[derive(Debug, Clone)]
pub struct Bundle {
    pub manifest: Manifest,
    /// In the order of the manifest.
    contents: Vec<Vec<u8>>,
}

impl Bundle {
    /// The content of a file, such as [`crate::part::TRACE`].
    pub fn part(&self, path: &str) -> Option<&[u8]> {
        self.parts().find(|(p, _)| *p == path).map(|(_, bytes)| bytes)
    }

    /// All of them, in their order.
    pub fn parts(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.manifest.files.iter().zip(&self.contents).map(|(f, bytes)| (f.path.as_str(), bytes.as_slice()))
    }
}

/// Reads a bundle. The memory it takes is that of the files in it, 64 MiB at most, and of the manifest.
pub fn read(input: impl Read) -> Result<Bundle, ReadError> {
    let mut gz = gzip::Reader::new(input)?;
    let text = match tar::next(&mut gz, MAX_MANIFEST_BYTES)? {
        Some((path, text)) if path == MANIFEST => text,
        _ => return Err(ReadError::NotABundle(format!("the archive does not begin with {MANIFEST}"))),
    };
    let manifest = parse(&text)?;
    let mut contents = Vec::with_capacity(manifest.files.len());
    let mut left = MAX_BYTES;
    for f in &manifest.files {
        let Some((path, bytes)) = tar::next(&mut gz, left.min(MAX_FILE_BYTES))? else {
            return Err(ReadError::Damaged(format!("{} is not in it", f.path)));
        };
        if path != f.path || bytes.len() as u64 != f.bytes || gzip::crc32(&bytes) != f.crc32 {
            return Err(ReadError::Damaged(format!("{path} is not what the manifest says")));
        }
        left -= f.bytes;
        contents.push(bytes);
    }
    if let Some((path, _)) = tar::next(&mut gz, left.min(MAX_FILE_BYTES))? {
        return Err(ReadError::Damaged(format!("the manifest does not name {path}")));
    }
    gz.end()?;
    Ok(Bundle { manifest, contents })
}

/// Fields that it does not know are passed over: a later server may add some.
fn parse(text: &[u8]) -> Result<Manifest, ReadError> {
    let wrong = |what: &str| ReadError::Damaged(format!("{MANIFEST} has no {what}"));
    let v: Value = serde_json::from_slice(text).map_err(|e| ReadError::Damaged(format!("{MANIFEST}: {e}")))?;
    match v["format"].as_str() {
        Some(FORMAT) => {}
        Some(f) if f.starts_with("sparkplug-bundle/") => {
            let f: String = f.chars().take(40).collect();
            return Err(ReadError::NotABundle(format!("its format is {f:?}, and this sparkplug knows {FORMAT:?}")));
        }
        _ => return Err(ReadError::NotABundle(format!("{MANIFEST} is of another program"))),
    }
    let string = |v: &Value| v.as_str().map(str::to_string);
    let reason = match &v["reason"] {
        Value::String(r) if r == "asked" => Reason::Asked,
        r => Reason::Fault { message: string(&r["fault"]["message"]).ok_or_else(|| wrong("reason"))? },
    };
    let list = v["files"].as_array().ok_or_else(|| wrong("list of files"))?;
    if list.len() > MAX_FILES {
        return Err(ReadError::TooLarge(format!("{} files, and a bundle has at most {MAX_FILES}", list.len())));
    }
    // Only paths that an archive may have: an error may show one on somebody's terminal.
    let entry = |f: &Value| {
        let path = string(&f["path"]).filter(|p| tar::is_path(p))?;
        let crc32 = u32::from_str_radix(f["crc32"].as_str()?, 16).ok()?;
        Some(FileEntry { path, bytes: f["bytes"].as_u64()?, crc32 })
    };
    let files: Vec<FileEntry> = list.iter().map(entry).collect::<Option<_>>().ok_or_else(|| wrong("list of files"))?;
    // Of two files with one name `tar` leaves the last, and this would show the first.
    let mut names = HashSet::from([MANIFEST]);
    if let Some(f) = files.iter().find(|f| !names.insert(&f.path)) {
        return Err(ReadError::Damaged(format!("{} is in it twice", f.path)));
    }
    Ok(Manifest {
        reason,
        version: string(&v["version"]).ok_or_else(|| wrong("version"))?,
        git_sha: string(&v["git_sha"]).ok_or_else(|| wrong("commit"))?,
        created_unix_ms: v["created_unix_ms"].as_u64().ok_or_else(|| wrong("time"))?,
        files,
    })
}

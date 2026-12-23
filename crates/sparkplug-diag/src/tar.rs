//! Tar archives in the ustar format (POSIX.1), as far as a bundle needs them: regular files with names of
//! up to 100 bytes. The headers name no user and no group.
use std::io::{self, Write};

use crate::gzip;
use crate::ReadError;

pub(crate) const BLOCK: usize = 512;
/// The name field. The prefix field could hold more, which no part needs.
const MAX_PATH: usize = 100;
/// Eleven octal digits.
const MAX_NUMBER: u64 = (1 << 33) - 1;

/// Whether a part may have this path: a relative one of plain characters, without `.` and `..`.
pub(crate) fn is_path(p: &str) -> bool {
    let plain = |c: u8| c.is_ascii_alphanumeric() || b"._-".contains(&c);
    p.len() <= MAX_PATH && p.split('/').all(|dir| !dir.is_empty() && dir != "." && dir != ".." && dir.bytes().all(plain))
}

/// `path` is one, and the numbers fit.
fn header(path: &str, bytes: u64, unix_s: u64) -> [u8; BLOCK] {
    let mut h = [0; BLOCK];
    let mut put = |at: usize, text: &str| h[at..at + text.len()].copy_from_slice(text.as_bytes());
    put(0, path);
    put(100, "0000644");
    // The user and the group, by number.
    put(108, "0000000");
    put(116, "0000000");
    put(124, &format!("{bytes:011o}"));
    put(136, &format!("{unix_s:011o}"));
    // The checksum is made as if there were spaces in its place.
    put(148, "        ");
    // A regular file.
    put(156, "0");
    put(257, "ustar\x0000");
    put(329, "0000000");
    put(337, "0000000");
    let sum: u32 = h.iter().map(|b| *b as u32).sum();
    h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    h
}

pub(crate) fn put(out: &mut impl Write, path: &str, bytes: &[u8], unix_s: u64) -> io::Result<()> {
    if !is_path(path) || bytes.len() as u64 > MAX_NUMBER {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{path:?} cannot be a part of a bundle")));
    }
    out.write_all(&header(path, bytes.len() as u64, unix_s.min(MAX_NUMBER)))?;
    out.write_all(bytes)?;
    out.write_all(&[0; BLOCK][..padding(bytes.len())])
}

/// The end of an archive: two empty blocks.
pub(crate) fn finish(out: &mut impl Write) -> io::Result<()> {
    out.write_all(&[0; 2 * BLOCK])
}

fn padding(bytes: usize) -> usize {
    bytes.next_multiple_of(BLOCK) - bytes
}

/// The next file, of at most `limit` bytes; `None` at the end of the archive. The memory for a file is taken
/// once, for the length its header gives, and not before that length is known to be within the limit.
pub(crate) fn next<R: io::Read>(input: &mut gzip::Reader<R>, limit: u64) -> Result<Option<(String, Vec<u8>)>, ReadError> {
    let damaged = |what: &str| Err(ReadError::Damaged(what.into()));
    let mut h = [0; BLOCK];
    input.fill(&mut h)?;
    if h == [0; BLOCK] {
        input.fill(&mut h)?;
        return if h == [0; BLOCK] { Ok(None) } else { damaged("its end is not one") };
    }
    let number = |field: &[u8]| std::str::from_utf8(&field[..11]).ok().and_then(|t| u64::from_str_radix(t, 8).ok());
    let name = h[..MAX_PATH].split(|b| *b == 0).next().unwrap_or_default();
    let path = std::str::from_utf8(name).ok().filter(|p| is_path(p));
    let (Some(path), Some(bytes), Some(unix_s)) = (path, number(&h[124..136]), number(&h[136..148])) else {
        return damaged("a file in it has a wrong header");
    };
    // Whatever else the header holds has to be what this module puts there.
    if bytes > MAX_NUMBER || unix_s > MAX_NUMBER || header(path, bytes, unix_s) != h {
        return damaged("a file in it has a wrong header");
    }
    if bytes > limit {
        return Err(ReadError::TooLarge(format!("{path} has {bytes} bytes, and {limit} are left of what a bundle may hold")));
    }
    let path = path.to_string();
    let mut content = vec![0; bytes as usize];
    input.fill(&mut content)?;
    let pad = &mut h[..padding(bytes as usize)];
    input.fill(pad)?;
    if pad.iter().any(|b| *b != 0) {
        return damaged("there is something between two files");
    }
    Ok(Some((path, content)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_is_what_the_standard_says() {
        let h = header("host/meminfo", 0o1750, 0o7);
        let field = |at: usize, n: usize| std::str::from_utf8(&h[at..at + n]).unwrap();
        assert_eq!(&h[..13], b"host/meminfo\0");
        assert_eq!((field(100, 8), field(108, 8), field(116, 8)), ("0000644\0", "0000000\0", "0000000\0"));
        assert_eq!((field(124, 12), field(136, 12)), ("00000001750\0", "00000000007\0"));
        assert_eq!((field(156, 1), field(257, 8)), ("0", "ustar\x0000"));
        assert!(h[265..329].iter().all(|b| *b == 0), "neither a user's name nor a group's");
        let sum: u32 = h.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { *b as u32 }).sum();
        assert_eq!(field(148, 8), format!("{sum:06o}\0 "));
        // A name of 100 bytes takes the whole field, without a zero behind it.
        let long = "x".repeat(100);
        assert_eq!((&header(&long, 0, 0)[..100], header(&long, 0, 0)[100]), (long.as_bytes(), b'0'));
    }

    /// Eleven octal digits hold a size of nearly 8 GiB and a time in the year 2242. A later one becomes that.
    #[test]
    fn a_number_never_leaves_its_field() {
        let h = header("a", MAX_NUMBER, MAX_NUMBER);
        assert_eq!((&h[116..124], &h[124..136], &h[136..148]), (&b"0000000\0"[..], &b"77777777777\0"[..], &b"77777777777\0"[..]));
        for unix_s in [MAX_NUMBER + 1, u64::MAX] {
            let mut out = vec![];
            put(&mut out, "a", b"b", unix_s).unwrap();
            assert_eq!((out.len(), &out[..BLOCK]), (2 * BLOCK, &header("a", 1, MAX_NUMBER)[..]));
        }
        for (bytes, more) in [(0, 0), (1, 511), (511, 1), (512, 0), (513, 511), (1024, 0)] {
            assert_eq!(padding(bytes), more, "{bytes}");
        }
    }

    #[test]
    fn paths_stay_below_where_the_archive_is_unpacked() {
        for p in ["manifest.json", "host/meminfo", "a/b/c", ".hidden", "x..y", &"x".repeat(100)] {
            assert!(is_path(p), "{p}");
        }
        let long = "x".repeat(101);
        for p in ["", "/etc/passwd", "..", "../x", "a/../b", "a//b", "a/", "/", ".", "a b", "a\nb", "a\0b", "\u{1b}[31m", "é", "\u{202e}a", "a\\b", &long] {
            assert!(!is_path(p), "{p}");
            assert_eq!(put(&mut vec![], p, b"", 0).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
    }
}

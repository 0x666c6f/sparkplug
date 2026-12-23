//! The file: other programs open it, and a damaged or a hostile one does no harm.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::ErrorKind;
use std::process::Command;

use common::{meta, packed, part, Random};
use sparkplug_diag::{examine, read, write, Meta, Part, ReadError, Reason, Redactor};

/// Counts what the thread of a test has allocated: now, and at most.
struct Counting;

thread_local! {
    static NOW: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn count(bytes: isize) {
    let now = NOW.get() + bytes;
    NOW.set(now);
    PEAK.set(PEAK.get().max(now));
}

// SAFETY: everything is passed on to the allocator of the system.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(l.size() as isize);
        // SAFETY: as the caller promises.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count(l.size() as isize);
        // SAFETY: as the caller promises.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count(-(l.size() as isize));
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The result of `f`, and the most memory it had at one time.
fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = NOW.get();
    PEAK.set(before);
    let result = f();
    (result, (PEAK.get() - before) as usize)
}

const LONG: &str = "a/path/of/exactly/one/hundred/characters/0123456789/0123456789/0123456789/0123456789/0123456789/0123";

/// Parts of every length at which something changes: nothing, a block of tar, a block of gzip.
fn parts() -> Vec<Part> {
    let bytes = |n: usize| (0..n).map(|i| (i * 7 % 251) as u8).collect::<Vec<u8>>();
    vec![
        part("empty.json", ""),
        part("trace.jsonl", bytes(200_000)),
        part("host/one", bytes(1)),
        part("host/block", bytes(512)),
        part("host/more", bytes(513)),
        part("b65535", bytes(65_535)),
        part("b65536", bytes(65_536)),
        part(LONG, "the last one"),
        part("host/empty", ""),
    ]
}

#[test]
fn tar_and_gzip_open_a_bundle_and_so_does_the_reader() {
    assert_eq!(LONG.len(), 100);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join(meta(Reason::Asked).file_name());
    let bytes = packed(&parts());
    std::fs::write(&file, &bytes).unwrap();
    let run = |program: &str, args: &[&str]| {
        let out = Command::new(program).args(args).arg(&file).env("LC_ALL", "C").output().unwrap();
        assert!(out.status.success() && out.stderr.is_empty(), "{program} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    run("gzip", &["-t"]);
    let names: Vec<&str> = std::iter::once("manifest.json").chain(parts().iter().map(|p| p.path)).collect();
    assert_eq!(run("tar", &["-tzf"]).lines().collect::<Vec<_>>(), names);
    let long = run("tar", &["--utc", "-tvzf"]);
    assert!(long.lines().all(|l| l.starts_with("-rw-r--r-- 0/0 ") && l.contains(" 2026-12-22 08:00 ")), "{long}");

    let out = dir.path().join("out");
    std::fs::create_dir(&out).unwrap();
    run("tar", &["-C", out.to_str().unwrap(), "-xzf"]);
    let bundle = read(&bytes[..]).unwrap();
    assert_eq!(bundle.parts().count(), parts().len());
    for p in parts() {
        assert!(std::fs::read(out.join(p.path)).unwrap() == p.bytes, "{} by tar", p.path);
        assert!(bundle.part(p.path) == Some(&p.bytes), "{}", p.path);
    }
    assert_eq!(bundle.part("nothing"), None);

    // The manifest, for whoever reads it without a program: what it is comes first, and each file has a line.
    let manifest = std::fs::read_to_string(out.join("manifest.json")).unwrap();
    let mut lines = manifest.lines();
    assert_eq!(
        lines.next(),
        Some(r#"{"format":"sparkplug-bundle/1","created_unix_ms":1797926400123,"reason":"asked","version":"0.1.0","git_sha":"6d795e7","files":["#)
    );
    assert_eq!(lines.next(), Some(r#"  {"path":"empty.json","bytes":0,"crc32":"00000000"},"#));
    let m = &bundle.manifest;
    assert_eq!((&m.reason, m.version.as_str(), m.git_sha.as_str(), m.created_unix_ms), (&Reason::Asked, "0.1.0", "6d795e7", 1_797_926_400_123));
    assert_eq!(m.files.iter().find(|f| f.path == "host/one").map(|f| (f.bytes, f.crc32)), Some((1, crc32(&[0]))));
}

/// Times that a header cannot hold, and sizes on both sides of a block.
#[test]
fn a_bundle_of_any_time_and_size_can_be_opened() {
    let sizes = [("s0", 0), ("s1", 1), ("s511", 511), ("s512", 512), ("s513", 513), ("s1023", 1023), ("s1024", 1024), ("s1025", 1025)];
    let parts = sizes.map(|(path, n)| part(path, vec![b'x'; n]));
    let dir = tempfile::tempdir().unwrap();
    for created_unix_ms in [0, 999, 8_589_934_592_000, u64::MAX] {
        let (meta, mut out) = (Meta { created_unix_ms, ..meta(Reason::Asked) }, vec![]);
        write(&parts, &meta, &Redactor::new(), &mut out).unwrap();
        let bundle = read(&out[..]).unwrap();
        assert_eq!(bundle.manifest.created_unix_ms, created_unix_ms);
        assert!(bundle.parts().map(|(path, bytes)| (path, bytes.len())).eq(sizes));
        let file = dir.path().join(meta.file_name());
        std::fs::write(&file, &out).unwrap();
        let tar = Command::new("tar").arg("-tzf").arg(&file).output().unwrap();
        assert!(tar.status.success() && tar.stderr.is_empty(), "{created_unix_ms}: {}", String::from_utf8_lossy(&tar.stderr));
        assert_eq!(String::from_utf8(tar.stdout).unwrap().lines().skip(1).collect::<Vec<_>>(), sizes.map(|(path, _)| path));
    }
}

#[test]
fn a_bundle_without_parts_is_one() {
    let bundle = read(&packed(&[])[..]).unwrap();
    assert_eq!(bundle.parts().count(), 0);
    let mut out = vec![];
    let message = "device fault: \"Xid 79\"\n";
    write(&[], &meta(Reason::Fault { message: message.into() }), &Redactor::new(), &mut out).unwrap();
    assert_eq!(read(&out[..]).unwrap().manifest.reason, Reason::Fault { message: message.into() });
}

#[test]
fn whatever_is_written_can_be_read_again() {
    // An engine may say more than fits into a manifest, which then has the beginning.
    let message = "\u{1}é".repeat(100_000);
    let mut out = vec![];
    write(&[], &meta(Reason::Fault { message: message.clone() }), &Redactor::new(), &mut out).unwrap();
    assert_eq!(read(&out[..]).unwrap().manifest.reason, Reason::Fault { message: message.chars().take(4096).collect() });
    // A part that gets longer when its key goes: up to the limit it is taken, and beyond it refused.
    let limit = 32 << 20;
    let with_key = |bytes: usize| part("config.json", format!("{{\"api_key\":\"k\",\"pad\":\"{}\"}}", "x".repeat(bytes - 24)));
    let bundle = read(&packed(&[with_key(limit - 2)])[..]).unwrap();
    assert_eq!(bundle.part("config.json").map(<[u8]>::len), Some(limit));
    let mut out = vec![];
    let e = write(&[with_key(limit)], &meta(Reason::Asked), &Redactor::new(), &mut out).unwrap_err();
    assert!(e.kind() == ErrorKind::InvalidInput && out.is_empty(), "{e}");
}

#[test]
fn a_bundle_that_is_cut_off_or_changed_anywhere_is_refused() {
    // A small one, at every place there is.
    let small = packed(&[part("doctor.json", r#"{"ok":true}"#), part("host/kernel", "7.0.0\n")]);
    let mut random = Random(22);
    for at in 0..small.len() {
        let (cut, most) = peak(|| read(&small[..at]).err());
        assert!(cut.is_some(), "cut off at {at}");
        assert!(most < small.len() + (64 << 10), "{most} bytes of memory, cut off at {at}");
        let mut changed = small.clone();
        changed[at] ^= 1 + random.below(255) as u8;
        let (error, most) = peak(|| read(&changed[..]).err());
        assert!(error.is_some(), "changed at {at}");
        assert!(most < small.len() + (64 << 10), "{most} bytes of memory, changed at {at}");
    }
    // One with several blocks, at 500 places.
    let large = packed(&parts());
    for _ in 0..500 {
        let at = random.below(large.len());
        let (cut, most) = peak(|| read(&large[..at]).err());
        assert!(cut.is_some_and(|e| !matches!(e, ReadError::Io(_))), "cut off at {at}");
        assert!(most < large.len() + (64 << 10), "{most} bytes of memory, cut off at {at}");
        let mut changed = large.clone();
        changed[at] ^= 1 << random.below(8);
        let (error, most) = peak(|| read(&changed[..]).err());
        assert!(error.is_some(), "changed at {at}");
        assert!(most < large.len() + (64 << 10), "{most} bytes of memory, changed at {at}");
    }
}

/// Bit by bit, as the standard has it.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |c, b| (0..8).fold(c ^ *b as u32, |c, _| if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }))
}

/// The archive in a gzip file of stored blocks.
fn unpacked(gz: &[u8]) -> Vec<u8> {
    let (mut tar, mut at) = (vec![], 10);
    loop {
        let n = u16::from_le_bytes([gz[at + 1], gz[at + 2]]) as usize;
        tar.extend(&gz[at + 5..at + 5 + n]);
        if gz[at] == 1 {
            return tar;
        }
        at += 5 + n;
    }
}

/// A gzip file with all its sums right, whatever is in it.
fn repacked(tar: &[u8]) -> Vec<u8> {
    let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    let blocks = tar.chunks(65_535).count();
    for (i, block) in tar.chunks(65_535).enumerate() {
        let n = block.len() as u16;
        gz.push((i + 1 == blocks) as u8);
        gz.extend(n.to_le_bytes());
        gz.extend((!n).to_le_bytes());
        gz.extend(block);
    }
    gz.extend(crc32(tar).to_le_bytes());
    gz.extend((tar.len() as u32).to_le_bytes());
    gz
}

/// Puts `text` into the header at `at` and makes its checksum right.
fn with_field(tar: &mut [u8], header: usize, at: usize, text: &[u8]) {
    let h = &mut tar[header..header + 512];
    h[at..at + text.len()].copy_from_slice(text);
    h[148..156].fill(b' ');
    let sum: u32 = h.iter().map(|b| *b as u32).sum();
    h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
}

#[test]
fn a_hostile_file_is_refused_within_the_limits() {
    let gz = packed(&[part("doctor.json", r#"{"ok":true}"#), part("host/kernel", "7.0.0\n")]);
    let tar = unpacked(&gz);
    assert!(repacked(&tar) == gz);
    let files: Vec<(String, Vec<u8>)> = read(&gz[..]).unwrap().parts().map(|(p, bytes)| (p.into(), bytes.into())).collect();
    let (manifest, second) = (512..1024, 1024);
    // Whoever changes the archive can make the sum of gzip right again.
    let mut random = Random(7);
    for at in 0..tar.len() {
        let mut changed = tar.clone();
        changed[at] ^= 1 + random.below(255) as u8;
        let changed = repacked(&changed);
        let (result, most) = peak(|| read(&changed[..]));
        assert!(most < gz.len() + (64 << 10), "{most} bytes of memory, changed at {at}");
        // Nobody vouches for what the manifest says of the server, but for the files it does itself.
        let same = |b: sparkplug_diag::Bundle| b.parts().map(|(p, bytes)| (p.to_string(), bytes.to_vec())).eq(files.iter().cloned());
        assert!(result.map_or(true, |b| manifest.contains(&at) && same(b)), "changed at {at}");
    }
    let refused = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut changed = tar.clone();
        change(&mut changed);
        let gz = repacked(&changed);
        let (result, most) = peak(|| read(&gz[..]));
        assert!(most < 65 << 20, "{most} bytes of memory");
        result.err().map(|e| e.to_string()).unwrap()
    };
    // Lengths that nothing stands behind.
    assert!(refused(&|t| with_field(t, second, 124, b"77777777777\0")).starts_with("too large: doctor.json has 8589934591 bytes"));
    assert!(refused(&|t| with_field(t, second, 124, b"00170000000\0")).contains("ends too early"));
    assert!(refused(&|t| with_field(t, 0, 124, b"00000200001\0")).starts_with("too large: manifest.json"));
    // A sign before the number, and the form in which GNU tar has those that are too large for eleven digits.
    assert!(refused(&|t| with_field(t, second, 124, b"-0000000001\0")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 124, b"+0000000013\0")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 124, b"\x80\0\0\0\0\0\0\0\0\0\0\x0b")).contains("wrong header"));
    // Names that lead somewhere else, links, and names that the manifest does not have.
    assert!(refused(&|t| with_field(t, second, 0, b"../../.bashrc\0")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 0, b"/etc/passwd\0")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 156, b"2")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 0, b"doctor.json\0.sh")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 0, b"doctor.js\xc3\xa9")).contains("wrong header"));
    assert!(refused(&|t| with_field(t, second, 0, b"Doctor.json\0")).contains("Doctor.json is not what the manifest says"));
    // Files more or fewer than the manifest says.
    let file = second..second + 1024;
    assert!(refused(&|t| drop(t.drain(file.clone()))).contains("host/kernel is not what the manifest says"));
    assert!(refused(&|t| t.truncate(tar.len() - 1024 - 1024)).contains("ends too early"));
    assert!(refused(&|t| {
        let again = t[file.clone()].to_vec();
        let end = t.len() - 1024;
        t.splice(end..end, again);
    })
    .contains("the manifest does not name doctor.json"));
    let last = second + 1024..second + 2048;
    assert_eq!(refused(&|t| drop(t.drain(last.clone()))), "damaged: host/kernel is not in it");
    // The same for a name that would colour the terminal on which it is shown.
    let said = refused(&|t| {
        t.drain(last.clone());
        let at = t.windows(11).position(|w| w == b"host/kernel").unwrap();
        t[at..at + 11].copy_from_slice(br"\u001b[31mx");
    });
    assert_eq!(said, "damaged: manifest.json has no list of files");
    assert!(refused(&|t| t.extend([0; 512])).contains("goes on after its end"));
}

#[test]
fn a_name_that_is_there_twice_is_refused() {
    let tar = unpacked(&packed(&[part("snapshot.json", "{}"), part("host/pressure", "some\n")]));
    for name in ["snapshot.json", "manifest.json"] {
        let mut changed = tar.clone();
        let at = changed.windows(name.len()).position(|w| w == b"host/pressure").unwrap();
        changed[at..at + name.len()].copy_from_slice(name.as_bytes());
        // The manifest and the first file take 1,024 bytes each.
        with_field(&mut changed, 2048, 0, name.as_bytes());
        assert_eq!(read(&repacked(&changed)[..]).unwrap_err().to_string(), format!("damaged: {name} is in it twice"));
    }
}

#[test]
fn what_is_too_long_is_not_made_into_values() {
    // These would take sixteen times the memory of the text.
    let numbers = |n: usize| format!("{{\"type\":\"span\",\"a\":[{}0]}}\n", "0,".repeat(n));
    let bundle = read(&packed(&[part("trace.jsonl", numbers(4 << 20)), part("snapshot.json", numbers(3 << 20))])[..]).unwrap();
    let (findings, most) = peak(|| examine(&bundle));
    assert_eq!(findings.iter().map(|f| f.kind.as_str()).collect::<Vec<_>>(), ["unreadable"; 2]);
    assert!(most < 1 << 20, "{most} bytes of memory");
}

#[test]
fn what_is_no_bundle_gets_a_word_on_why() {
    let error = |bytes: &[u8]| read(bytes).err().map(|e| e.to_string()).unwrap();
    assert_eq!(error(b""), "damaged: it ends too early");
    assert!(error(b"{\"schema\": 1, \"frame\": {}}").starts_with("not a bundle of sparkplug: it is no gzip file"));
    // Made by gzip itself, which stores the time and compresses.
    let mut gz = vec![0x1f, 0x8b, 8, 0, 1, 2, 3, 4, 0, 3];
    gz.extend([0x4b, 0x04, 0x00]);
    assert!(error(&gz).starts_with("not a bundle of sparkplug: another program made this gzip file"));

    let tar = unpacked(&packed(&[]));
    let with_manifest = |old: &str, new: &str| {
        assert_eq!(old.len(), new.len());
        let at = tar.windows(old.len()).position(|w| w == old.as_bytes()).unwrap();
        let mut changed = tar.clone();
        changed[at..at + new.len()].copy_from_slice(new.as_bytes());
        error(&repacked(&changed))
    };
    assert_eq!(
        with_manifest("sparkplug-bundle/1", "sparkplug-bundle/2"),
        "not a bundle of sparkplug: its format is \"sparkplug-bundle/2\", and this sparkplug knows \"sparkplug-bundle/1\""
    );
    assert_eq!(with_manifest("sparkplug-bundle/1", "something-else/001"), "not a bundle of sparkplug: manifest.json is of another program");
    assert_eq!(with_manifest("\"version\"", "\"verfion\""), "damaged: manifest.json has no version");
    assert_eq!(with_manifest("\"asked\"", "\"askfd\""), "damaged: manifest.json has no reason");
    assert!(with_manifest("\"files\":[]", "\"files\":[ ").starts_with("damaged: manifest.json: "));
    // A version as long as a manifest may be. What is said about it is short.
    let text = format!("{{\"format\":\"sparkplug-bundle/{}\"}}", "9".repeat(60_000));
    let mut long = tar.clone();
    with_field(&mut long, 0, 124, format!("{:011o}", text.len()).as_bytes());
    let padding = text.len().next_multiple_of(512) - text.len();
    long.splice(512..1024, text.bytes().chain(std::iter::repeat_n(0, padding)));
    let said = error(&repacked(&long));
    assert!(said.starts_with("not a bundle of sparkplug: its format is \"sparkplug-bundle/999") && said.len() < 200, "{said}");

    // Any bytes at all.
    let mut random = Random(5);
    for n in 0..2000 {
        let bytes: Vec<u8> = (0..n % 700).map(|_| random.next() as u8).collect();
        assert!(read(&bytes[..]).is_err());
        assert!(read(&[&packed(&[])[..10], &bytes].concat()[..]).is_err());
    }
}

#[test]
fn an_error_of_the_disk_is_none_of_the_file() {
    struct Broken;
    impl std::io::Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("the disk is gone"))
        }
    }
    assert!(matches!(read(Broken), Err(ReadError::Io(e)) if e.to_string() == "the disk is gone"));
}

/// A signal may come at any read, also at the one that finds the end of the file.
#[test]
fn a_signal_is_no_error() {
    struct Signals<'a> {
        file: &'a [u8],
        now: bool,
    }
    impl std::io::Read for Signals<'_> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.now = !self.now;
            if self.now {
                return Err(ErrorKind::Interrupted.into());
            }
            self.file.read(out)
        }
    }
    let file = packed(&parts());
    for now in [false, true] {
        assert_eq!(read(Signals { file: &file, now }).unwrap().parts().count(), parts().len());
        assert!(matches!(read(Signals { file: &[&file[..], b"x"].concat(), now }), Err(ReadError::Damaged(m)) if m.contains("after its end")));
    }
}

/// At the other end there may be a pipe, which takes and gives a few bytes at a time, or a disk with little room.
#[test]
fn a_bundle_goes_through_a_pipe_and_not_onto_a_full_disk() {
    struct Pipe {
        bytes: Vec<u8>,
        room: usize,
        calls: usize,
    }
    impl Pipe {
        /// How many of them go now.
        fn some(&mut self, most: usize) -> std::io::Result<usize> {
            self.calls += 1;
            if self.calls % 3 == 0 {
                return Err(ErrorKind::Interrupted.into());
            }
            Ok(most.min(1 + self.calls % 7))
        }
    }
    impl std::io::Write for Pipe {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let n = self.some(data.len())?.min(self.room - self.bytes.len());
            self.bytes.extend(&data[..n]);
            if n == 0 && !data.is_empty() {
                return Err(ErrorKind::StorageFull.into());
            }
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl std::io::Read for Pipe {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let n = self.some(out.len())?.min(self.bytes.len());
            for (to, from) in out.iter_mut().zip(self.bytes.drain(..n)) {
                *to = from;
            }
            Ok(n)
        }
    }
    let parts = [part("doctor.json", r#"{"ok":true}"#), part("host/kernel", "7.0.0\n")];
    let whole = packed(&parts);
    let through = |room: usize| {
        let mut pipe = Pipe { bytes: vec![], room, calls: 0 };
        (write(&parts, &meta(Reason::Asked), &Redactor::new(), &mut pipe), pipe)
    };
    let (written, pipe) = through(whole.len());
    assert!(written.is_ok() && pipe.bytes == whole);
    assert_eq!(read(pipe).unwrap().parts().count(), 2);
    for room in 0..whole.len() {
        let (written, pipe) = through(room);
        assert_eq!(written.unwrap_err().kind(), ErrorKind::StorageFull, "room for {room} bytes");
        assert!(pipe.bytes == whole[..room], "room for {room} bytes");
    }
}

#[test]
fn parts_that_no_reader_would_take_are_not_written() {
    let refused = |parts: &[Part]| {
        let mut out = vec![];
        let e = write(parts, &meta(Reason::Asked), &Redactor::new(), &mut out).unwrap_err();
        assert!(e.kind() == ErrorKind::InvalidInput && out.is_empty(), "{e}");
    };
    for path in ["", "/etc/passwd", "../up", "a//b", "manifest.json", "with space"] {
        refused(&[part(path, "x")]);
    }
    refused(&[part("twice", "x"), part("other", ""), part("twice", "y")]);
    refused(&[part("large", vec![0; (32 << 20) + 1])]);
    refused(&[part("a", vec![0; 30 << 20]), part("b", vec![0; 30 << 20]), part("c", vec![0; 30 << 20])]);
    let many: Vec<Part> = (0..65).map(|i| part(Box::leak(format!("f{i}").into_boxed_str()), "")).collect();
    refused(&many);
    assert_eq!(read(&packed(&many[..64])[..]).unwrap().parts().count(), 64);

    // Nor a manifest. What an error of the engine and 64 files take at most is far from its limit.
    let write = |version: String, message: String| {
        let (meta, mut out) = (Meta { version, ..meta(Reason::Fault { message }) }, vec![]);
        write(&[part("a", "b")], &meta, &Redactor::new(), &mut out).map(|()| out)
    };
    let bundle = read(&write("0.1.0".into(), "\u{1}".repeat(100_000)).unwrap()[..]).unwrap();
    assert_eq!(bundle.manifest.reason, Reason::Fault { message: "\u{1}".repeat(4096) });
    for (n, fits) in [(60_000, true), (70_000, false)] {
        match write("9".repeat(n), String::new()) {
            Ok(out) => assert!(fits && read(&out[..]).unwrap().manifest.version.len() == n),
            Err(e) => assert!(!fits && e.kind() == ErrorKind::InvalidInput && e.to_string().starts_with("a bundle cannot hold \"manifest.json\" of 70"), "{e}"),
        }
    }
}

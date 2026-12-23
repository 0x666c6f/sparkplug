//! What the kernel says about the machine and the process.
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::{part, Part};

/// More than any of these files has.
const MAX_BYTES: u64 = 64 << 10;

/// The files below `host/`: the memory and the pressure of the machine, the status, the limits and the control
/// group of this process, and the version of the kernel. What cannot be read is left out.
pub fn host_parts() -> Vec<Part> {
    parts_below(Path::new("/"))
}

/// `root` is where `/proc` and `/sys` are.
fn parts_below(root: &Path) -> Vec<Part> {
    let read = |path: &str| text_of(&root.join(path));
    // The lines of all three, each with its name in front.
    let pressure = || {
        let lines = ["cpu", "io", "memory"].map(|of| {
            let text = read(&format!("proc/pressure/{of}")).unwrap_or_default();
            text.lines().map(|l| format!("{of} {l}\n")).collect::<String>()
        });
        Some(lines.concat()).filter(|s| !s.is_empty())
    };
    [
        (part::MEMINFO, read("proc/meminfo")),
        ("host/pressure", pressure()),
        ("host/status", read("proc/self/status")),
        ("host/limits", read("proc/self/limits")),
        ("host/cgroup", cgroup(root)),
        ("host/kernel", read("proc/sys/kernel/osrelease")),
    ]
    .into_iter()
    .filter_map(|(path, text)| Some(Part { path, bytes: text?.into_bytes() }))
    .collect()
}

/// What a file has, as far as it can be read. A sandbox puts an empty one or a device in the place of one that it hides: then there
/// is none.
fn bytes_of(path: &Path) -> Option<Vec<u8>> {
    // Anything else is not even opened: a pipe waits for somebody who writes, and a device may have no end.
    fs::metadata(path).ok().filter(fs::Metadata::is_file)?;
    lines_of(File::open(path).ok()?)
}

/// The same as text. A name in it that is no UTF-8 does not make the rest unreadable.
fn text_of(path: &Path) -> Option<String> {
    bytes_of(path).map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// The lines, but for one that is cut off: half of a number is another number.
fn lines_of(input: impl Read) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let read = input.take(MAX_BYTES).read_to_end(&mut bytes);
    if read.is_err() || bytes.len() as u64 == MAX_BYTES {
        bytes.truncate(bytes.iter().rposition(|b| *b == b'\n').map_or(0, |last| last + 1));
    }
    Some(bytes).filter(|b| !b.is_empty())
}

/// The group, and what it allows and has used: a unit with `MemoryMax=` ends a server that the machine itself
/// has room for.
fn cgroup(root: &Path) -> Option<String> {
    let bytes = bytes_of(&root.join("proc/self/cgroup"))?;
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    let group = bytes.split(|b| *b == b'\n').find_map(|l| l.strip_prefix(b"0::/")).unwrap_or_default();
    if group.split(|b| *b == b'/').any(|dir| dir == b"..") {
        return Some(text);
    }
    // A container may have the name that its group has outside, and nothing there. Then its own is the nearest one above.
    let mount = root.join("sys/fs/cgroup");
    let dir = Path::new(OsStr::from_bytes(group)).ancestors().map(|dir| mount.join(dir)).find(|dir| dir.is_dir()).unwrap_or(mount.clone());
    for name in ["memory.current", "memory.high", "memory.max", "memory.swap.max", "memory.events", "cpu.max"] {
        for line in text_of(&dir.join(name)).unwrap_or_default().lines() {
            text += &format!("{name} {line}\n");
        }
    }
    Some(text)
}

/// What this machine is called. Where a sandbox hides `/proc/sys`, the file says it that the name is set from, or the variable that
/// a container has.
pub(crate) fn name_of(root: &Path, variable: Option<OsString>) -> Option<String> {
    let of = |path: &str| {
        let text = text_of(&root.join(path))?;
        text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_string)
    };
    let said = || variable.map(|v| v.to_string_lossy().trim().to_string()).filter(|v| !v.is_empty());
    of("proc/sys/kernel/hostname").or_else(|| of("etc/hostname")).or_else(said)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_made_up_machine_is_read_as_it_is() {
        let root = tempfile::tempdir().unwrap();
        let put = |path: &str, text: &str| {
            let path = root.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        put("proc/meminfo", "MemTotal: 1 kB\n");
        put("proc/pressure/memory", "some avg10=0.00\nfull avg10=0.50\n");
        put("proc/pressure/io", "some avg10=1.00\n");
        put("proc/self/cgroup", "0::/system.slice/sparkplug.service\n");
        put("sys/fs/cgroup/system.slice/sparkplug.service/memory.max", "max\n");
        put("sys/fs/cgroup/system.slice/sparkplug.service/memory.events", "low 0\noom_kill 1\n");
        put("proc/sys/kernel/osrelease", "7.0.0\n");
        let parts = parts_below(root.path());
        let parts: Vec<_> = parts.iter().map(|p| (p.path, std::str::from_utf8(&p.bytes).unwrap())).collect();
        assert_eq!(
            parts,
            [
                ("host/meminfo", "MemTotal: 1 kB\n"),
                ("host/pressure", "io some avg10=1.00\nmemory some avg10=0.00\nmemory full avg10=0.50\n"),
                ("host/cgroup", "0::/system.slice/sparkplug.service\nmemory.max max\nmemory.events low 0\nmemory.events oom_kill 1\n"),
                ("host/kernel", "7.0.0\n"),
            ]
        );
        assert_eq!(parts_below(&root.path().join("nothing")), []);
    }

    /// Writes files below `root`.
    fn put(root: &Path, files: &[(&str, &[u8])]) {
        for (path, bytes) in files {
            let path = root.join(OsStr::from_bytes(path.as_bytes()));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
    }

    /// The parts as text, by the last piece of their names.
    fn read(root: &Path) -> Vec<(&'static str, String)> {
        parts_below(root).into_iter().map(|p| (p.path.trim_start_matches("host/"), String::from_utf8(p.bytes).unwrap())).collect()
    }

    /// Hidden by a sandbox, forbidden, gone, or something else in its place: each is left out, and nothing waits for any of them.
    #[test]
    fn what_cannot_be_read_is_left_out_and_the_rest_is_there() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        put(&root, &[("proc/self/limits", b""), ("proc/sys/kernel/osrelease", b"7.0.0\n"), ("proc/pressure/x", b""), ("proc/self/cgroup", b"0::/\n")]);
        fs::create_dir(root.join("proc/meminfo")).unwrap();
        symlink("nowhere", root.join("proc/self/status")).unwrap();
        symlink("/dev/null", root.join("proc/pressure/cpu")).unwrap();
        symlink("/dev/zero", root.join("proc/pressure/io")).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(root.join("proc/pressure/memory")).status().unwrap().success());
        let (tx, rx) = std::sync::mpsc::channel();
        let there = root.clone();
        std::thread::spawn(move || tx.send(read(&there)));
        let parts = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("it waits for a pipe or a device");
        assert_eq!(parts, [("cgroup", "0::/\n".into()), ("kernel", "7.0.0\n".to_string())]);

        // One that points at itself, and one that nobody may read. Root may read it all the same.
        symlink("meminfo", root.join("proc/meminfo/meminfo")).unwrap();
        fs::remove_file(root.join("proc/self/cgroup")).unwrap();
        symlink("cgroup", root.join("proc/self/cgroup")).unwrap();
        let forbidden = root.join("proc/sys/kernel/osrelease");
        fs::set_permissions(&forbidden, fs::Permissions::from_mode(0o000)).unwrap();
        let may = File::open(&forbidden).is_ok();
        assert_eq!(read(&root).iter().map(|p| p.0).collect::<Vec<_>>(), if may { vec!["kernel"] } else { vec![] });
    }

    #[test]
    fn a_file_is_read_up_to_its_last_whole_line() {
        /// Gives some bytes and then fails.
        struct Breaks<'a>(&'a [u8]);
        impl Read for Breaks<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                match self.0.read(buf)? {
                    0 => Err(std::io::ErrorKind::NotConnected.into()),
                    n => Ok(n),
                }
            }
        }
        let broken = |text: &'static str| lines_of(Breaks(text.as_bytes())).map(|b| String::from_utf8(b).unwrap());
        assert_eq!(broken("MemTotal: 125 kB\nMemAvailable: 6"), Some("MemTotal: 125 kB\n".into()));
        assert_eq!((broken("MemTotal: 12"), broken("")), (None, None));
        // Without an error a last line may be without its end.
        assert_eq!(lines_of(&b"MemTotal: 125 kB\nMemFree: 6"[..]).unwrap(), b"MemTotal: 125 kB\nMemFree: 6");

        // Longer than any of them is, and as long as may be.
        let line = |i: usize| format!("Line{i:04}: {}\n", "7".repeat(53));
        let most: String = (0..1024).map(line).collect();
        assert_eq!(most.len() as u64, MAX_BYTES);
        assert_eq!(lines_of(most.as_bytes()).unwrap(), most.as_bytes());
        assert_eq!(lines_of(format!("x{most}").as_bytes()).unwrap(), format!("x{}", &most[..most.len() - 64]).as_bytes());
        assert_eq!(lines_of("7".repeat(100_000).as_bytes()), None);
        assert_eq!(lines_of(std::io::repeat(b'\n')).unwrap().len() as u64, MAX_BYTES);
    }

    #[test]
    fn a_name_that_is_no_text_hides_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), &[("proc/self/status", b"Name:\t\xff\xfex\nThreads:\t5\n"), ("proc/self/cgroup", b"0::/a.slice/\xffx.service\n")]);
        let group = dir.path().join("sys/fs/cgroup/a.slice").join(OsStr::from_bytes(b"\xffx.service"));
        fs::create_dir_all(&group).unwrap();
        fs::write(group.join("memory.max"), "4096\n").unwrap();
        let expected = [("status", "Name:\t\u{fffd}\u{fffd}x\nThreads:\t5\n"), ("cgroup", "0::/a.slice/\u{fffd}x.service\nmemory.max 4096\n")];
        assert_eq!(read(dir.path()), expected.map(|(name, text)| (name, text.to_string())));
    }

    /// Which directory has the limits of a group, by the name that the process is given for it.
    #[test]
    fn a_container_finds_its_own_group() {
        for (name, there, found) in [
            // Its own, the one that it is within, and with the name outside of the container the mount itself.
            ("0::/a.slice/b.service\n", "a.slice/b.service", true),
            ("0::/a.slice/b.service\n", "a.slice", true),
            ("12:cpu,cpuacct:/docker/4f\n0::/docker/4f\n", "", true),
            ("0::/\n", "", true),
            // Of another one there is nothing to say.
            ("0::/../b.service\n", "b.service", false),
            ("0::/a.slice\n", "a.slice/b.service", false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            put(dir.path(), &[("proc/self/cgroup", name.as_bytes()), (&format!("sys/fs/cgroup/{there}/memory.max"), b"4096\n")]);
            assert_eq!(read(dir.path()), [("cgroup", format!("{name}{}", if found { "memory.max 4096\n" } else { "" }))], "{name}{there}");
        }
        // Without any of them the name is still worth having.
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), &[("proc/self/cgroup", b"0::/a.slice\n")]);
        assert_eq!(read(dir.path()), [("cgroup", "0::/a.slice\n".to_string())]);
    }

    #[test]
    fn the_name_of_a_machine_is_found_where_the_kernel_may_not_tell_it() {
        let dir = tempfile::tempdir().unwrap();
        let name = |variable: &str| name_of(dir.path(), Some(variable.into()));
        assert_eq!((name(""), name(" llm-7 ")), (None, Some("llm-7".into())));
        assert_eq!(name_of(dir.path(), None), None);
        put(dir.path(), &[("etc/hostname", b"# set by hand\n\nllm-8.example.org\n")]);
        assert_eq!(name("llm-7").unwrap(), "llm-8.example.org");
        // Hidden behind an empty file, and there.
        put(dir.path(), &[("proc/sys/kernel/hostname", b"")]);
        assert_eq!(name("llm-7").unwrap(), "llm-8.example.org");
        put(dir.path(), &[("proc/sys/kernel/hostname", b"llm-\xff\n")]);
        assert_eq!(name("llm-7").unwrap(), "llm-\u{fffd}");
    }
}

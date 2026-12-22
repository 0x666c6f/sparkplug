//! What the kernel says about the machine and the process.
use std::fs::File;
use std::io::Read;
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
    let read = |path: &str| {
        let mut bytes = Vec::new();
        File::open(root.join(path)).ok()?.take(MAX_BYTES).read_to_end(&mut bytes).ok()?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    };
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
        ("host/cgroup", cgroup(read)),
        ("host/kernel", read("proc/sys/kernel/osrelease")),
    ]
    .into_iter()
    .filter_map(|(path, text)| Some(Part { path, bytes: text?.into_bytes() }))
    .collect()
}

/// The group, and what it allows and has used: a unit with `MemoryMax=` ends a server that the machine itself
/// has room for.
fn cgroup(read: impl Fn(&str) -> Option<String>) -> Option<String> {
    let mut text = read("proc/self/cgroup")?;
    let group = text.lines().find_map(|l| l.strip_prefix("0::/")).unwrap_or_default().to_string();
    if group.split('/').any(|dir| dir == "..") {
        return Some(text);
    }
    for name in ["memory.current", "memory.high", "memory.max", "memory.swap.max", "memory.events", "cpu.max"] {
        for line in read(&format!("sys/fs/cgroup/{group}/{name}")).unwrap_or_default().lines() {
            text += &format!("{name} {line}\n");
        }
    }
    Some(text)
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
}

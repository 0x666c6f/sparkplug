//! The machine and this process, from `/proc` and `/sys` below a root that tests replace.
//!
//! On GB10 the GPU and the CPU share one memory, and `MemAvailable` is the figure that tells how much of it is left: NVML has none
//! there, and what CUDA allocated is in no figure of the process.
use std::ffi::CString;
use std::fs::File;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use sparkplug_core::telemetry::MemInfo;

/// Memory of the machine, or of the container if that has less.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Machine {
    pub total: u64,
    pub available: u64,
    pub page_cache: u64,
    pub dirty: u64,
    pub swap_free: u64,
    /// Percent of the last ten seconds in which some task waited for memory; `None` on a kernel that does not say.
    pub pressure: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Process {
    pub resident: u64,
    /// The part of it that is no page of a file: heap and stacks.
    pub anonymous: u64,
    pub virtual_: u64,
    pub threads: u64,
    pub cpu_s: f64,
    pub started_unix_s: Option<f64>,
    pub open_fds: Option<u64>,
    pub max_fds: Option<u64>,
}

pub(crate) struct Host {
    root: PathBuf,
    /// Clock ticks per second in `/proc/self/stat`.
    ticks: f64,
}

impl Host {
    pub fn new(root: PathBuf) -> Host {
        // SAFETY: `sysconf` reads a constant of the system.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        Host { root, ticks: if ticks > 0 { ticks as f64 } else { 100.0 } }
    }

    /// What is no UTF-8 is replaced: the kernel cuts the name of a process after 15 bytes, which may be in the middle of a character,
    /// and the figures behind it are fine.
    fn read(&self, path: &str) -> Option<String> {
        let bytes = std::fs::read(self.root.join(path)).ok()?;
        Some(String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    pub fn machine(&self) -> Option<Machine> {
        let text = self.read("proc/meminfo")?;
        let m = MemInfo::parse(&text);
        let mut out = Machine {
            total: m.total,
            available: m.available,
            page_cache: m.page_cache,
            dirty: m.dirty,
            swap_free: kib(&text, "SwapFree:"),
            pressure: self.read("proc/pressure/memory").and_then(|t| some_avg10(&t)),
        };
        if let Some((max, left)) = self.container() {
            out.available = out.available.min(left);
            out.total = out.total.min(max);
        }
        Some(out)
    }

    /// The limit of the control group that has the least left, and how much that is: a group above this process may be the tighter
    /// one. The page cache is not in the way, as it is not in `MemAvailable`: the kernel takes it back first, and the pages of the
    /// artifact alone would fill most limits.
    fn container(&self) -> Option<(u64, u64)> {
        let groups = self.read("proc/self/cgroup")?;
        let of = |line: &str, controller: &str| line.split_once(controller).map(|(_, path)| path.trim().trim_matches('/').to_string());
        let v2 = groups.lines().find_map(|l| l.starts_with("0::").then(|| of(l, "::")).flatten());
        let v1 = groups.lines().find_map(|l| of(l, ":memory:"));
        let files = [
            ("sys/fs/cgroup", v2, ["memory.max", "memory.current"], ["inactive_file", "active_file"]),
            ("sys/fs/cgroup/memory", v1, ["memory.limit_in_bytes", "memory.usage_in_bytes"], ["total_inactive_file", "total_active_file"]),
        ];
        let mut tightest: Option<(u64, u64)> = None;
        for (mount, path, [max, used], cached) in files {
            let Some(path) = path else { continue };
            // Inside a container the path may be the one outside, which is not there: the group is then the mount itself.
            for dir in Path::new(&path).ancestors() {
                let read = |file: &str| self.read(Path::new(mount).join(dir).join(file).to_str()?);
                let number = |file: &str| read(file)?.trim().parse::<u64>().ok();
                let (Some(max), Some(used)) = (number(max), number(used)) else { continue };
                let stat = read("memory.stat").unwrap_or_default();
                let cache: u64 = cached.iter().filter_map(|k| field(&stat, k)).sum();
                let left = max.saturating_sub(used.saturating_sub(cache));
                if tightest.is_none_or(|t| left < t.1) {
                    tightest = Some((max, left));
                }
            }
        }
        tightest
    }

    pub fn process(&self) -> Option<Process> {
        let status = self.read("proc/self/status")?;
        // The name of the process may hold spaces and brackets; the fields begin behind the last one.
        let stat = self.read("proc/self/stat").unwrap_or_default();
        let fields: Vec<f64> = stat.rsplit(')').next().unwrap_or("").split_ascii_whitespace().skip(1).map(|v| v.parse().unwrap_or(0.0)).collect();
        let at = |i: usize| fields.get(i - 4).copied(); // numbered as in proc(5), where the state is the third
        let booted = self.read("proc/stat").and_then(|t| field(&t, "btime"));
        let limits = self.read("proc/self/limits").unwrap_or_default();
        Some(Process {
            resident: kib(&status, "VmRSS:"),
            anonymous: kib(&status, "RssAnon:"),
            virtual_: kib(&status, "VmSize:"),
            threads: field(&status, "Threads:").unwrap_or(0),
            cpu_s: (at(14).unwrap_or(0.0) + at(15).unwrap_or(0.0)) / self.ticks,
            started_unix_s: booted.zip(at(22)).map(|(b, start)| b as f64 + start / self.ticks),
            open_fds: std::fs::read_dir(self.root.join("proc/self/fd")).ok().map(|d| d.count() as u64),
            max_fds: limits.lines().find_map(|l| l.strip_prefix("Max open files")?.split_ascii_whitespace().next()?.parse().ok()),
        })
    }

    /// The sums over all mappings of the process, in bytes by the kernel's names. The kernel walks the page tables for it.
    pub fn mappings(&self) -> Vec<(String, u64)> {
        let text = self.read("proc/self/smaps_rollup").unwrap_or_default();
        let line = |l: &str| {
            let (key, value) = l.split_once(':')?;
            Some((key.to_string(), value.trim().strip_suffix(" kB")?.parse::<u64>().ok()?.saturating_mul(1024)))
        };
        text.lines().filter_map(line).filter(|(_, v)| *v > 0).collect()
    }
}

/// The number behind `key` at the start of a line.
fn field(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut words = l.split_ascii_whitespace();
        (words.next()? == key).then(|| words.next()?.parse().ok())?
    })
}

/// The bytes behind `key`, which the kernel counts in KiB; 0 where it does not say.
fn kib(text: &str, key: &str) -> u64 {
    field(text, key).unwrap_or(0).saturating_mul(1024)
}

/// `some avg10=1.53 avg60=0.87 avg300=0.20 total=11223`
fn some_avg10(text: &str) -> Option<f64> {
    let some = text.lines().find_map(|l| l.strip_prefix("some "))?;
    some.split_ascii_whitespace().find_map(|w| w.strip_prefix("avg10=")?.parse().ok()).filter(|p: &f64| p.is_finite())
}

/// How much of a part of a file is in the page cache. `None` if it cannot be known: to a process that neither owns the file nor may
/// write to it the kernel says that every page is there.
pub(crate) fn cached_bytes(path: &Path, range: Range<u64>) -> Option<u64> {
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    let name = CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `name` is a string that ends with a zero, and both calls only ask.
    let may = unsafe { libc::geteuid() == meta.uid() || libc::access(name.as_ptr(), libc::W_OK) == 0 };
    if !may {
        return None;
    }
    // SAFETY: a constant of the system.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    const PIECE: u64 = 1 << 30;
    let mut resident = vec![0u8; (PIECE / page) as usize];
    let mut pages = 0;
    let (from, to) = (range.start / page * page, range.end.min(meta.len()));
    for at in (from..to).step_by(PIECE as usize) {
        let len = PIECE.min(to - at) as usize;
        // SAFETY: a new mapping of `len` bytes that only `mincore` looks at, which reads none of them; it is gone before the next.
        // `resident` has a byte for every page of a piece.
        let known = unsafe {
            let map = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), at as libc::off_t);
            if map == libc::MAP_FAILED {
                return None;
            }
            let known = libc::mincore(map, len, resident.as_mut_ptr().cast()) == 0;
            libc::munmap(map, len);
            known
        };
        if !known {
            return None;
        }
        pages += resident[..(len as u64).div_ceil(page) as usize].iter().filter(|&&r| r & 1 == 1).count() as u64;
    }
    Some((pages * page).min(to.saturating_sub(range.start)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up `/proc` and `/sys`.
    fn tree(files: &[(&str, &str)]) -> (tempfile::TempDir, Host) {
        let dir = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let host = Host { root: dir.path().into(), ticks: 100.0 };
        (dir, host)
    }

    const GB10: &str = "MemTotal:       127533224 kB\nMemFree:         2103112 kB\nMemAvailable:   64160156 kB\nBuffers:          412312 kB\nCached:         35253906 kB\nSwapCached:            0 kB\nDirty:              1024 kB\nSwapTotal:      16777212 kB\nSwapFree:       16777208 kB\n";
    const STATUS: &str = "Name:\tsparkplug\nUmask:\t0002\nVmPeak:\t99999999 kB\nVmSize:\t88888888 kB\nVmLck:\t       0 kB\nVmRSS:\t 1402344 kB\nRssAnon:\t  402344 kB\nRssFile:\t 1000000 kB\nRssShmem:\t       0 kB\nThreads:\t47\n";
    const STAT: &str =
        "4711 (spark (plug) x) S 1 4711 4711 0 -1 4194304 100 0 0 0 5021 979 0 0 20 0 47 0 360050 91022221312 350586 18446744073709551615 1 1 0\n";

    /// A Spark: no container, a kernel with pressure figures.
    #[test]
    fn a_gb10_says_what_is_left_of_its_one_memory() {
        let (_dir, host) = tree(&[
            ("proc/meminfo", GB10),
            ("proc/pressure/memory", "some avg10=1.53 avg60=0.87 avg300=0.20 total=11223\nfull avg10=9.00 avg60=0.00 avg300=0.00 total=0\n"),
            ("proc/self/cgroup", "0::/system.slice/sparkplug.service\n"),
            ("sys/fs/cgroup/system.slice/sparkplug.service/memory.max", "max\n"),
            ("sys/fs/cgroup/system.slice/sparkplug.service/memory.current", "33000000000\n"),
            ("proc/self/status", STATUS),
            ("proc/self/stat", STAT),
            ("proc/stat", "cpu  1 2 3 4\nbtime 1797900000\nprocesses 12\n"),
            ("proc/self/limits", "Limit                     Soft Limit           Hard Limit           Units     \nMax processes             1                    2                    processes \nMax open files            65536                524288               files     \n"),
            ("proc/self/fd/0", ""),
            ("proc/self/fd/1", ""),
            ("proc/self/fd/7", ""),
        ]);
        let want = Machine {
            total: 127_533_224 << 10,
            available: 64_160_156 << 10,
            page_cache: 35_253_906 << 10,
            dirty: 1 << 20,
            swap_free: 16_777_208 << 10,
            pressure: Some(1.53),
        };
        assert_eq!(host.machine(), Some(want));
        let want = Process {
            resident: 1_402_344 << 10,
            anonymous: 402_344 << 10,
            virtual_: 88_888_888 << 10,
            threads: 47,
            cpu_s: 60.0,
            started_unix_s: Some(1_797_903_600.5),
            open_fds: Some(3),
            max_fds: Some(65_536),
        };
        assert_eq!(host.process(), Some(want));
    }

    /// An x86 machine of 256 GB. The container may have 64 GiB, of which it holds 50, 31 of them pages of the artifact; the pod
    /// around it has a little less left. The same with the older control groups.
    #[test]
    fn in_a_container_its_limit_counts() {
        let meminfo = "MemTotal: 263921664 kB\nMemAvailable: 201326592 kB\nCached: 40000000 kB\nDirty: 0 kB\nSwapFree: 0 kB\n";
        let (max, used, stat) = ("68719476736\n", "53687091200\n", "anon 20000000000\nfile 33285996544\ninactive_file 32212254720\nactive_file 1073741824\n");
        let left = 68_719_476_736 - (53_687_091_200 - 33_285_996_544);
        let v2 = [
            ("proc/meminfo", meminfo),
            ("proc/self/cgroup", "0::/kubepods/pod7/c1\n"),
            ("sys/fs/cgroup/kubepods/pod7/c1/memory.max", max),
            ("sys/fs/cgroup/kubepods/pod7/c1/memory.current", used),
            ("sys/fs/cgroup/kubepods/pod7/c1/memory.stat", stat),
        ];
        let (_dir, host) = tree(&v2);
        let m = host.machine().unwrap();
        assert_eq!((m.total, m.available, m.pressure), (68_719_476_736, left, None));

        let mut tighter = v2.to_vec();
        tighter.extend([("sys/fs/cgroup/kubepods/pod7/memory.max", "70000000000\n"), ("sys/fs/cgroup/kubepods/pod7/memory.current", "30000000000\n")]);
        let (_dir, host) = tree(&tighter);
        assert_eq!(host.machine().map(|m| (m.total, m.available)), Some((70_000_000_000, 40_000_000_000)));

        // The path is the one outside the container, whose files are not here.
        let (_dir, host) = tree(&[
            ("proc/meminfo", meminfo),
            ("proc/self/cgroup", "12:cpu,cpuacct:/docker/4f\n5:memory:/docker/4f\n0::/docker/4f\n"),
            ("sys/fs/cgroup/memory/memory.limit_in_bytes", max),
            ("sys/fs/cgroup/memory/memory.usage_in_bytes", used),
            ("sys/fs/cgroup/memory/memory.stat", "total_inactive_file 32212254720\ntotal_active_file 1073741824\ninactive_file 5\n"),
        ]);
        assert_eq!(host.machine().map(|m| (m.total, m.available)), Some((68_719_476_736, left)));
    }

    /// An old kernel: no pressure file, no control groups, no `RssAnon`. What is not there is unknown, and nothing else suffers.
    #[test]
    fn without_pressure_files_the_rest_is_still_known() {
        let (_dir, host) = tree(&[("proc/meminfo", GB10), ("proc/self/status", "VmSize: 2048 kB\nVmRSS: 1024 kB\n")]);
        let m = host.machine().unwrap();
        assert_eq!((m.available, m.pressure), (64_160_156 << 10, None));
        let p = host.process().unwrap();
        assert_eq!((p.resident, p.virtual_, p.threads, p.cpu_s), (1 << 20, 2 << 20, 0, 0.0));
        assert_eq!((p.started_unix_s, p.open_fds, p.max_fds), (None, None, None));
        let (_dir, nothing) = tree(&[]);
        assert_eq!((nothing.machine(), nothing.process(), nothing.mappings()), (None, None, vec![]));
    }

    /// The kernel keeps 15 bytes of a name, and cuts it wherever that is: here in the middle of a character.
    #[test]
    fn a_name_that_is_cut_in_the_middle_of_a_character_hides_no_figure() {
        let (dir, host) = tree(&[("proc/meminfo", GB10)]);
        let cut = |text: &str, name: &str| {
            [&text.as_bytes()[..text.find(name).unwrap()], b"z\xc3", &text.as_bytes()[text.find(name).unwrap() + name.len()..]].concat()
        };
        std::fs::create_dir_all(dir.path().join("proc/self")).unwrap();
        std::fs::write(dir.path().join("proc/self/status"), cut(STATUS, "sparkplug")).unwrap();
        std::fs::write(dir.path().join("proc/self/stat"), cut(STAT, "spark")).unwrap();
        let p = host.process().expect("a process with an odd name");
        assert_eq!((p.resident, p.threads, p.cpu_s), (1_402_344 << 10, 47, 60.0));
    }

    /// Nobody promises that these files are whole. What is no number, or too large for one, breaks nothing.
    #[test]
    fn figures_beyond_all_measure_do_not_wrap() {
        let huge = u64::MAX;
        let (_dir, host) = tree(&[
            ("proc/meminfo", "MemTotal: 1024 kB\nMemAvailable: 512 kB\n"),
            ("proc/pressure/memory", "some avg10=nan avg60=inf\n"),
            ("proc/self/status", &format!("VmRSS: {huge} kB\nRssAnon: x kB\nVmSize:\nThreads: -3\n")),
            ("proc/self/smaps_rollup", &format!("Rss: {huge} kB\nPss: {huge}0 kB\n: 5 kB\n")),
        ]);
        let m = host.machine().unwrap();
        assert_eq!((m.total, m.available, m.swap_free, m.pressure), (1 << 20, 512 << 10, 0, None));
        let p = host.process().unwrap();
        assert_eq!((p.resident, p.anonymous, p.virtual_, p.threads), (u64::MAX, 0, 0, 0));
        assert_eq!(host.mappings()[0], ("Rss".into(), u64::MAX));
    }

    #[test]
    fn the_mappings_are_summed_up_by_the_kernel() {
        let (_dir, host) = tree(&[(
            "proc/self/smaps_rollup",
            "55d0a000-7ffd0000 ---p 00000000 00:00 0    [rollup]\nRss:             1402344 kB\nAnonymous:        402344 kB\nLocked:                0 kB\n",
        )]);
        assert_eq!(host.mappings(), [("Rss".into(), 1_402_344 << 10), ("Anonymous".into(), 402_344 << 10)]);
    }

    /// This machine and this process.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_running_system_answers() {
        let host = Host::new("/".into());
        let (m, p) = (host.machine().unwrap(), host.process().unwrap());
        assert!(m.total > 0 && m.available > 0 && m.available <= m.total);
        assert!(p.resident >= p.anonymous && p.anonymous > 0 && p.threads > 0 && p.open_fds.unwrap() > 0 && p.max_fds.unwrap() > 0);
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        assert!((0.0..86_400.0).contains(&(now + 2.0 - p.started_unix_s.unwrap())), "a test runs less than a day");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_just_written_is_in_the_page_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("artifact");
        std::fs::write(&path, vec![7u8; 300_001]).unwrap();
        assert_eq!(cached_bytes(&path, 0..300_001), Some(300_001));
        std::fs::write(&path, []).unwrap();
        assert_eq!((cached_bytes(&path, 0..u64::MAX), cached_bytes(&dir.path().join("none"), 0..1)), (Some(0), None));
    }
}

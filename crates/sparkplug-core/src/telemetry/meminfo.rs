//! Memory figures from `/proc`: of the machine (GB10: one physical pool shared by CPU and GPU), and
//! of this process. Read at scrape time and at admission, and on the engine thread only around the
//! capture of a step graph.

/// Calls `take` with every `Key:   value` line of a file under `/proc`, the value in bytes.
fn for_each(text: &str, mut take: impl FnMut(&str, u64)) {
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(key), Some(v)) = (it.next(), it.next()) else { continue };
        let Ok(v) = v.parse::<u64>() else { continue };
        take(key, if it.next() == Some("kB") { v.saturating_mul(1024) } else { v });
    }
}

/// The fields of `/proc/meminfo` sparkplug exports, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    /// `Cached`: the page cache, which holds the artifact under residency tiers A / A′ and any
    /// converter or checkpoint pages not yet dropped with `posix_fadvise(DONTNEED)`.
    pub page_cache: u64,
    pub dirty: u64,
    /// `AnonPages`: what all processes hold that no file has. It cannot be dropped, only swapped.
    pub anonymous: u64,
    /// `Committed_AS`: what the kernel has promised to all processes, touched or not. Device memory is
    /// not in it.
    pub committed: u64,
    /// `SwapTotal − SwapFree`.
    pub swap_used: u64,
}

impl MemInfo {
    /// Parses the text of `/proc/meminfo`.
    pub fn parse(text: &str) -> MemInfo {
        let mut m = MemInfo::default();
        let mut swap_free = 0;
        for_each(text, |key, bytes| match key {
            "MemTotal:" => m.total = bytes,
            "MemAvailable:" => m.available = bytes,
            "Cached:" => m.page_cache = bytes,
            "Dirty:" => m.dirty = bytes,
            "AnonPages:" => m.anonymous = bytes,
            "Committed_AS:" => m.committed = bytes,
            "SwapTotal:" => m.swap_used = bytes,
            "SwapFree:" => swap_free = bytes,
            _ => {}
        });
        m.swap_used = m.swap_used.saturating_sub(swap_free);
        m
    }

    /// The running system's figures; `None` where `/proc/meminfo` does not exist.
    pub fn read() -> Option<MemInfo> {
        std::fs::read_to_string("/proc/meminfo").ok().map(|t| MemInfo::parse(&t))
    }
}

/// What this process has of the machine's memory, in bytes. Device memory is in none of them: the
/// driver holds it, and only [`MemInfo::available`] shows it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemory {
    /// `VmData`: what the process may write and shares with nobody. All that it has allocated, touched
    /// or not, so this is what G-S1 holds against the plan of the start.
    pub committed: u64,
    /// `RssAnon`: what of that has pages.
    pub anonymous: u64,
    /// `RssFile`: pages of mapped files, the artifact's above all. The kernel can drop them.
    pub file: u64,
    /// `VmSwap`: anonymous pages that were moved out.
    pub swap: u64,
}

impl ProcessMemory {
    /// Parses the text of `/proc/<pid>/status`.
    pub fn parse(text: &str) -> ProcessMemory {
        let mut m = ProcessMemory::default();
        for_each(text, |key, bytes| match key {
            "VmData:" => m.committed = bytes,
            "RssAnon:" => m.anonymous = bytes,
            "RssFile:" => m.file = bytes,
            "VmSwap:" => m.swap = bytes,
            _ => {}
        });
        m
    }

    /// This process's figures; `None` where `/proc/self/status` does not exist.
    pub fn read() -> Option<ProcessMemory> {
        std::fs::read_to_string("/proc/self/status").ok().map(|t| ProcessMemory::parse(&t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number of kB that is no number of bytes in 64 bits is the most that there is, and no overflow.
    #[test]
    fn a_value_too_large_for_bytes_saturates() {
        let m = MemInfo::parse("MemTotal: 18446744073709551615 kB\nMemAvailable: 18014398509481984 kB\nCached: 2 kB\n");
        assert_eq!((m.total, m.available, m.page_cache), (u64::MAX, u64::MAX, 2048));
    }

    #[test]
    fn parses_the_kernel_format() {
        let t = "MemTotal:       130543592 kB\nMemFree:  1 kB\nMemAvailable:   100000000 kB\nBuffers: 5 kB\nCached:          23126016 kB\nSwapCached: 7 kB\n\
                 SwapTotal: 100 kB\nSwapFree: 60 kB\nDirty: 12 kB\nAnonPages: 3884008 kB\nCommitLimit: 9 kB\nCommitted_AS: 17767964 kB\n";
        let m = MemInfo::parse(t);
        let want = MemInfo {
            total: 130_543_592 * 1024,
            available: 100_000_000 * 1024,
            page_cache: 23_126_016 * 1024,
            dirty: 12 * 1024,
            anonymous: 3_884_008 * 1024,
            committed: 17_767_964 * 1024,
            swap_used: 40 * 1024,
        };
        assert_eq!(m, want, "SwapCached is not Cached, CommitLimit is not Committed_AS");
        assert_eq!(MemInfo::parse("garbage\n"), MemInfo::default());
    }

    #[test]
    fn parses_what_the_kernel_says_of_a_process() {
        let t = "Name:\tsparkplug\nVmPeak:\t 1405392 kB\nVmData:\t 1056128 kB\nVmRSS:\t    6532 kB\nRssAnon:\t    2012 kB\nRssFile:\t    4520 kB\nRssShmem:\t 3 kB\nVmSwap:\t       8 kB\nThreads:\t14\n";
        let kb = |n: u64| n * 1024;
        assert_eq!(ProcessMemory::parse(t), ProcessMemory { committed: kb(1_056_128), anonymous: kb(2_012), file: kb(4_520), swap: kb(8) });
        assert_eq!(ProcessMemory::parse("Name:\tVmData: x\n"), ProcessMemory::default());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_running_system_reports_its_memory() {
        let m = MemInfo::read().unwrap();
        assert!(m.total > 0 && m.available <= m.total && m.anonymous > 0 && m.committed > 0);
    }

    /// Memory counts as committed from its allocation on, and as anonymous once it is touched: the
    /// difference that an admission by memory goes by.
    #[cfg(target_os = "linux")]
    #[test]
    fn memory_is_committed_when_allocated_and_anonymous_when_touched() {
        // /proc/self/status counts every thread. A concurrent test can free more than
        // this one allocates between two reads. Run just this test in a fresh process.
        const CHILD: &str = "SPARKPLUG_TEST_MEMORY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let thread = std::thread::current();
            let name = thread.name().unwrap();
            let out =
                std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--test-threads=1"]).env(CHILD, "1").output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && log.contains("test result: ok. 1 passed;"), "{log}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }

        const BYTES: usize = 256 << 20;
        let near = |now: u64, before: u64, gained: usize| (now as i64 - before as i64 - gained as i64).abs() < BYTES as i64 / 2;
        let before = ProcessMemory::read().unwrap();
        let mut block = vec![0u8; BYTES];
        let allocated = ProcessMemory::read().unwrap();
        assert!(near(allocated.committed, before.committed, BYTES) && near(allocated.anonymous, before.anonymous, 0), "{before:?} {allocated:?}");
        block.iter_mut().step_by(4096).for_each(|b| *b = 1);
        let touched = ProcessMemory::read().unwrap();
        assert!(
            near(touched.committed, before.committed, BYTES) && near(touched.anonymous + touched.swap, before.anonymous + before.swap, BYTES),
            "{before:?} {touched:?}"
        );
        drop(std::hint::black_box(block));
        let freed = ProcessMemory::read().unwrap();
        assert!(near(freed.committed, before.committed, 0) && near(freed.anonymous, before.anonymous, 0), "{before:?} {freed:?}");
    }
}

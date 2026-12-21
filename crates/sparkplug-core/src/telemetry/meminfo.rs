//! Unified-memory figures from `/proc/meminfo` (GB10: one physical pool shared by CPU and GPU).
//! Read at scrape time, never on the engine thread.

/// The fields of `/proc/meminfo` sparkplug exports, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    /// `Cached`: the page cache, which holds the artifact under residency tiers A / A′ and any
    /// converter or checkpoint pages not yet dropped with `posix_fadvise(DONTNEED)`.
    pub page_cache: u64,
    pub dirty: u64,
}

impl MemInfo {
    /// Parses the text of `/proc/meminfo` (`Key:   value kB`).
    pub fn parse(text: &str) -> MemInfo {
        let mut m = MemInfo::default();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let (Some(key), Some(v)) = (it.next(), it.next()) else { continue };
            let Ok(v) = v.parse::<u64>() else { continue };
            let bytes = if it.next() == Some("kB") { v * 1024 } else { v };
            match key {
                "MemTotal:" => m.total = bytes,
                "MemAvailable:" => m.available = bytes,
                "Cached:" => m.page_cache = bytes,
                "Dirty:" => m.dirty = bytes,
                _ => {}
            }
        }
        m
    }

    /// The running system's figures; `None` where `/proc/meminfo` does not exist.
    pub fn read() -> Option<MemInfo> {
        std::fs::read_to_string("/proc/meminfo").ok().map(|t| MemInfo::parse(&t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_kernel_format() {
        let t = "MemTotal:       130543592 kB\nMemFree:  1 kB\nMemAvailable:   100000000 kB\nBuffers: 5 kB\nCached:          23126016 kB\nSwapCached: 0 kB\nDirty: 12 kB\n";
        let m = MemInfo::parse(t);
        assert_eq!(m.total, 130_543_592 * 1024);
        assert_eq!(m.available, 100_000_000 * 1024);
        assert_eq!(m.page_cache, 23_126_016 * 1024, "SwapCached is not Cached");
        assert_eq!(m.dirty, 12 * 1024);
        assert_eq!(MemInfo::parse("garbage\n"), MemInfo::default());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_running_system_reports_its_memory() {
        let m = MemInfo::read().unwrap();
        assert!(m.total > 0 && m.available <= m.total);
    }
}

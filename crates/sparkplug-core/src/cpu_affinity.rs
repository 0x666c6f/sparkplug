//! CPU affinity (`--cpu-affinity`): which CPUs the engine thread runs on, and which the rest of the
//! process.
//!
//! One thread drives the device. On a chip with two kinds of cores the system may run it on a slow one,
//! and it may run the threads of the HTTP server on the same L3 beside it. [`CpuAffinity`] keeps them
//! apart where somebody asks for it: by a list of CPUs, or by what Linux says of the machine
//! ([`Topology`]). Unless asked it changes nothing, and the tokens are the same either way.
//!
//! A thread starts with the CPUs of the one that makes it. So a process gives its first thread those of
//! the rest before it makes any other, and the engine thread, which would begin there too, takes its
//! own before it does anything else ([`pin_current_thread`]).
//!
//! Other systems than Linux have no such call, and nothing in sysfs to read. There every wish ends as an
//! error the caller can log, and the threads run where the system puts them.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::Path;
use std::str::FromStr;

/// The CPUs a mask has room for, as many as in the `cpu_set_t` of the C libraries.
const MAX_CPUS: u32 = 1024;

/// CPUs by their numbers, written as Linux writes them: `5-9,15-19`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CpuSet(BTreeSet<u32>);

impl CpuSet {
    pub fn contains(&self, cpu: u32) -> bool {
        self.0.contains(&cpu)
    }

    /// In ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().copied()
    }
}

impl FromStr for CpuSet {
    type Err = String;

    /// CPUs and ranges of them with commas in between. The error is the reason alone.
    fn from_str(s: &str) -> Result<CpuSet, String> {
        // Not `parse` alone: it takes a sign.
        let number = |n: &str| (!n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())).then(|| n.parse().unwrap_or(u32::MAX));
        let mut cpus = BTreeSet::new();
        for part in s.split(',') {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            let (first, last) = match (number(first), number(last)) {
                (Some(first), Some(last)) => (first, last),
                _ if s.is_empty() => return Err("the list is empty".into()),
                _ if part.is_empty() => return Err("there is nothing before, after or between two commas".into()),
                _ => return Err(format!("`{part}` is neither a CPU nor a range of CPUs")),
            };
            if first.max(last) >= MAX_CPUS {
                return Err(format!("`{part}` goes beyond CPU {}", MAX_CPUS - 1));
            }
            if first > last {
                return Err(format!("the range `{part}` runs backwards"));
            }
            cpus.extend(first..=last);
        }
        Ok(CpuSet(cpus))
    }
}

impl fmt::Display for CpuSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut cpus = self.iter().peekable();
        let mut comma = "";
        while let Some(first) = cpus.next() {
            let mut last = first;
            while let Some(next) = cpus.next_if_eq(&(last + 1)) {
                last = next;
            }
            write!(f, "{comma}{first}")?;
            if last > first {
                write!(f, "-{last}")?;
            }
            comma = ",";
        }
        Ok(())
    }
}

impl fmt::Debug for CpuSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CpuSet({self})")
    }
}

/// `--cpu-affinity`: which CPUs the threads of the process run on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum CpuAffinity {
    /// Wherever the system puts them.
    #[default]
    Off,
    /// The fast CPUs of a machine that has slower ones too ([`Topology::place`]).
    Auto,
    /// These, all threads alike.
    List(CpuSet),
}

impl FromStr for CpuAffinity {
    type Err = String;

    fn from_str(s: &str) -> Result<CpuAffinity, String> {
        match s {
            "off" => Ok(CpuAffinity::Off),
            "auto" => Ok(CpuAffinity::Auto),
            list => list.parse().map(CpuAffinity::List).map_err(|why| format!("{why}; it takes off, auto, or a list such as 5-9,15-19")),
        }
    }
}

impl fmt::Display for CpuAffinity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CpuAffinity::Off => f.write_str("off"),
            CpuAffinity::Auto => f.write_str("auto"),
            CpuAffinity::List(cpus) => cpus.fmt(f),
        }
    }
}

/// Who runs where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// The engine thread.
    pub engine: CpuSet,
    /// Every other thread of the process, those of the HTTP server above all.
    pub rest: CpuSet,
}

/// Why `auto` leaves the threads where the system puts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoPlacement {
    /// The system does not say how fast its CPUs are: another one than Linux, or a kernel that does not
    /// rate them.
    Unknown,
    /// None of them is clearly slower than another.
    OneKind,
    /// The fast ones are not for this process.
    NotOurs,
}

impl fmt::Display for NoPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            NoPlacement::Unknown => "the system does not say which CPUs are the fast ones",
            NoPlacement::OneKind => "the CPUs are all about as fast",
            NoPlacement::NotOurs => "this process may not use the fast CPUs",
        })
    }
}

/// Where Linux describes the CPUs ([`Topology::read`]).
pub const SYSFS: &str = "/sys/devices/system/cpu";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cpu {
    id: u32,
    /// How much it gets done, 1,024 for the fastest of the machine.
    capacity: u32,
    /// The CPUs it shares its L3 with, itself among them.
    l3: Option<CpuSet>,
}

/// The CPUs of a machine: how fast they are, and which of them share an L3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology(Vec<Cpu>);

impl Topology {
    /// Reads [`SYSFS`], or a directory laid out like it: `cpu*/cpu_capacity` and
    /// `cpu*/cache/index3/shared_cpu_list`. A CPU that is offline or not rated is left out.
    pub fn read(sysfs: &Path) -> Topology {
        let cpu = |id: u32| {
            let text = |file: &str| std::fs::read_to_string(sysfs.join(format!("cpu{id}/{file}"))).ok();
            // Not every CPU can be taken offline: those that cannot have no such file.
            if text("online").is_some_and(|online| online.trim() == "0") {
                return None;
            }
            let capacity = text("cpu_capacity")?.trim().parse().ok()?;
            Some(Cpu { id, capacity, l3: text("cache/index3/shared_cpu_list").and_then(|list| list.trim().parse().ok()) })
        };
        // `cpufreq` and `cpuidle` are in there too.
        let ids = std::fs::read_dir(sysfs).into_iter().flatten().flatten().filter_map(|e| e.file_name().to_str()?.strip_prefix("cpu")?.parse().ok());
        let mut cpus: Vec<Cpu> = ids.filter(|&id| id < MAX_CPUS).filter_map(cpu).collect();
        cpus.sort_by_key(|c| c.id);
        Topology(cpus)
    }

    /// What `auto` makes of it, of the CPUs in `allowed` (`None`: all of them). The fast ones are those in the
    /// upper half of the range from the slowest to the fastest CPU of the machine. They are divided by
    /// the L3 they share: the engine thread gets the cluster with the fastest, the rest of the process
    /// the others. If there is only one cluster, or not a word of the L3 of one of them, everybody gets
    /// all of them.
    ///
    /// The GB10 has two clusters of ten, each with five Cortex-A725 (718 and 731) and five Cortex-X925
    /// (997 in one; 1,017 and one of 1,024 in the other): 15-19 for the engine, 5-9 for the rest.
    pub fn place(&self, allowed: Option<&CpuSet>) -> Result<Placement, NoPlacement> {
        let rated = || self.0.iter().map(|c| c.capacity);
        let (Some(slowest), Some(fastest)) = (rated().min(), rated().max()) else { return Err(NoPlacement::Unknown) };
        // Less than a tenth apart, they are of one kind. The best ones of a chip clock a little higher, and
        // on a machine with nothing else the half above the middle would be one or two of them.
        if u64::from(slowest) * 10 > u64::from(fastest) * 9 {
            return Err(NoPlacement::OneKind);
        }
        let middle = slowest + (fastest - slowest) / 2;
        let fast: Vec<&Cpu> = self.0.iter().filter(|c| c.capacity > middle && allowed.is_none_or(|a| a.contains(c.id))).collect();
        let told_apart = fast.iter().all(|c| c.l3.is_some());
        let mut clusters: BTreeMap<Option<&CpuSet>, Vec<&Cpu>> = BTreeMap::new();
        for cpu in fast {
            clusters.entry(cpu.l3.as_ref().filter(|_| told_apart)).or_default().push(cpu);
        }
        let mut clusters: Vec<Vec<&Cpu>> = clusters.into_values().collect();
        // The best one last: by its fastest CPU, then by all it has together, then by number.
        clusters.sort_by_key(|c| (c.iter().map(|c| c.capacity).max(), c.iter().map(|c| u64::from(c.capacity)).sum::<u64>(), c[0].id));
        let ids = |cpus: &[&Cpu]| CpuSet(cpus.iter().map(|c| c.id).collect());
        let engine = ids(&clusters.pop().ok_or(NoPlacement::NotOurs)?);
        let rest = if clusters.is_empty() { engine.clone() } else { ids(&clusters.concat()) };
        Ok(Placement { engine, rest })
    }
}

/// The CPUs the calling thread may run on; `None` where the system does not say.
pub fn allowed() -> Option<CpuSet> {
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?.trim().parse().ok()
}

/// Gives these CPUs to the calling thread, and with it to every thread it makes from here on. Those that
/// are not there, or not for this process, are passed over; if none is left that is an error, and
/// nothing has changed.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpus: &CpuSet) -> io::Result<()> {
    use std::ffi::{c_int, c_ulong};
    // In the C library std links already: one function is no reason to depend on the `libc` crate.
    extern "C" {
        fn sched_setaffinity(pid: c_int, bytes: usize, mask: *const c_ulong) -> c_int;
    }
    const BITS: usize = c_ulong::BITS as usize;
    let mut mask = [0 as c_ulong; MAX_CPUS as usize / BITS];
    for cpu in cpus.iter().map(|cpu| cpu as usize) {
        mask[cpu / BITS] |= 1 << (cpu % BITS);
    }
    // SAFETY: the call reads `bytes` bytes of the mask, which is as long; pid 0 is the calling thread.
    match unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_: &CpuSet) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(s: &str) -> CpuSet {
        s.parse().unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    /// CPUs in groups of `(CPUs, capacity, L3)`.
    fn machine(groups: &[(&str, u32, Option<&str>)]) -> Topology {
        let mut cpus: Vec<Cpu> =
            groups.iter().flat_map(|&(ids, capacity, l3)| set(ids).0.into_iter().map(move |id| Cpu { id, capacity, l3: l3.map(set) })).collect();
        cpus.sort_by_key(|c| c.id);
        Topology(cpus)
    }

    /// The NVIDIA GB10 as its kernel describes it.
    const GB10: [(&str, u32, Option<&str>); 5] = [
        // Five Cortex-A725 and five Cortex-X925 to an L3.
        ("0-4", 718, Some("0-9")),
        ("5-9", 997, Some("0-9")),
        ("10-14", 731, Some("10-19")),
        ("15-18", 1017, Some("10-19")),
        ("19", 1024, Some("10-19")),
    ];

    /// `(engine, rest)`.
    fn placed(t: &Topology, allowed: Option<&str>) -> Result<(String, String), NoPlacement> {
        t.place(allowed.map(set).as_ref()).map(|p| (p.engine.to_string(), p.rest.to_string()))
    }

    fn who(engine: &str, rest: &str) -> Result<(String, String), NoPlacement> {
        Ok((engine.into(), rest.into()))
    }

    #[test]
    fn a_list_is_read_and_written_as_linux_does_it() {
        for (list, cpus, written) in [
            ("5-9,15-19", vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19], "5-9,15-19"),
            ("0", vec![0], "0"),
            ("3,1,2", vec![1, 2, 3], "1-3"),
            ("0-1,4", vec![0, 1, 4], "0-1,4"),
            // Named twice, and a range of one.
            ("5-7,6-8,7", vec![5, 6, 7, 8], "5-8"),
            ("7-7,1023", vec![7, 1023], "7,1023"),
        ] {
            let got = set(list);
            assert_eq!((got.iter().collect::<Vec<_>>(), got.to_string()), (cpus, written.to_string()), "{list}");
            assert_eq!(set(written), got);
        }
        assert!(set("5-9").contains(5) && set("5-9").contains(9) && !set("5-9").contains(10));
        assert_eq!(format!("{:?}", set("1,2,3")), "CpuSet(1-3)");
    }

    #[test]
    fn a_list_that_is_none_is_refused_and_the_reason_said() {
        let commas = "there is nothing before, after or between two commas";
        for (list, why) in [
            ("", "the list is empty"),
            (",", commas),
            ("5,,6", commas),
            (",5", commas),
            ("5-9,", commas),
            ("9-5", "the range `9-5` runs backwards"),
            ("0-3,9-5", "the range `9-5` runs backwards"),
            ("5-", "`5-` is neither a CPU nor a range of CPUs"),
            ("-5", "`-5` is neither a CPU nor a range of CPUs"),
            ("-", "`-` is neither a CPU nor a range of CPUs"),
            ("5-9-12", "`5-9-12` is neither a CPU nor a range of CPUs"),
            ("+5", "`+5` is neither a CPU nor a range of CPUs"),
            ("0x5", "`0x5` is neither a CPU nor a range of CPUs"),
            ("5.0", "`5.0` is neither a CPU nor a range of CPUs"),
            // As systemd's CPUAffinity= has it, and a space after the comma.
            ("5-9 15-19", "`5-9 15-19` is neither a CPU nor a range of CPUs"),
            ("5-9, 15-19", "` 15-19` is neither a CPU nor a range of CPUs"),
            // The kernel's groups are more than this needs.
            ("0-31:2/4", "`0-31:2/4` is neither a CPU nor a range of CPUs"),
            ("1024", "`1024` goes beyond CPU 1023"),
            ("0-1024", "`0-1024` goes beyond CPU 1023"),
            ("0-99999999999999999999", "`0-99999999999999999999` goes beyond CPU 1023"),
        ] {
            assert_eq!(list.parse::<CpuSet>(), Err(why.to_string()), "{list:?}");
            let refused = list.parse::<CpuAffinity>().unwrap_err();
            assert!(refused.starts_with(why) && refused.ends_with("off, auto, or a list such as 5-9,15-19"), "{refused}");
        }
    }

    #[test]
    fn the_setting_is_off_auto_or_a_list() {
        assert_eq!(CpuAffinity::default(), CpuAffinity::Off);
        for (text, want) in [("off", CpuAffinity::Off), ("auto", CpuAffinity::Auto), ("5-9,15-19", CpuAffinity::List(set("5-9,15-19")))] {
            assert_eq!((text.parse(), want.to_string()), (Ok(want), text.to_string()));
        }
        for text in ["on", "Auto", "OFF", "auto,5", " off"] {
            assert!(text.parse::<CpuAffinity>().is_err(), "{text}");
        }
    }

    #[test]
    fn the_engine_gets_the_faster_cluster_of_a_gb10_and_the_rest_the_other() {
        assert_eq!(placed(&machine(&GB10), None), who("15-19", "5-9"));
        // It is the capacity that decides, not the number.
        let turned = machine(&[("0-4", 1024, Some("0-9")), ("5-9", 718, Some("0-9")), ("10-14", 997, Some("10-19")), ("15-19", 718, Some("10-19"))]);
        assert_eq!(placed(&turned, None), who("0-4", "10-14"));
    }

    #[test]
    fn one_cluster_of_fast_cpus_is_for_everybody() {
        // Two kinds on one L3.
        assert_eq!(placed(&machine(&[("0-3", 446, Some("0-7")), ("4-7", 1024, Some("0-7"))]), None), who("4-7", "4-7"));
        // Two clusters, and only one of them has fast ones.
        assert_eq!(placed(&machine(&[("0-3", 446, Some("0-3")), ("4-7", 1024, Some("4-7"))]), None), who("4-7", "4-7"));
        // Nobody says who shares an L3, or one of the fast CPUs does not: the fastest is not to end up alone
        // on an L3 it has in common with the rest.
        for silent in [&["0-4", "5-9", "10-14", "15-18", "19"][..], &["19"]] {
            let groups: Vec<_> = GB10.iter().map(|&(ids, capacity, l3)| (ids, capacity, l3.filter(|_| !silent.contains(&ids)))).collect();
            assert_eq!(placed(&machine(&groups), None), who("5-9,15-19", "5-9,15-19"), "{silent:?}");
        }
        // Of a slow one it does not matter.
        let groups: Vec<_> = GB10.iter().map(|&(ids, capacity, l3)| (ids, capacity, l3.filter(|_| capacity > 731))).collect();
        assert_eq!(placed(&machine(&groups), None), who("15-19", "5-9"));
    }

    #[test]
    fn of_more_clusters_the_engine_gets_the_best_and_the_rest_all_others() {
        let three = |a, b, c| machine(&[("0-3", 300, Some("0-3")), ("4-5", a, Some("4-5")), ("6-7", b, Some("6-7")), ("8-9", c, Some("8-9"))]);
        assert_eq!(placed(&three(900, 1024, 950), None), who("6-7", "4-5,8-9"));
        // Equally fast: the one with more of them, then the one with the higher numbers.
        let uneven = machine(&[("0-3", 300, Some("0-3")), ("4-7", 1024, Some("4-7")), ("8-9", 1024, Some("8-9"))]);
        assert_eq!(placed(&uneven, None), who("4-7", "8-9"));
        assert_eq!(placed(&three(1024, 1024, 1024), None), who("8-9", "4-7"));
        // One of a middling kind counts with the kind it is nearer to.
        let kinds = machine(&[("0-3", 300, Some("0-7")), ("4", 660, Some("0-7")), ("5", 665, Some("0-7")), ("6-7", 1024, Some("0-7"))]);
        assert_eq!(placed(&kinds, None), who("5-7", "5-7"));
    }

    #[test]
    fn cpus_of_one_kind_are_left_to_the_system() {
        for groups in [&[("0-15", 1024, Some("0-15"))][..], &[("0-7", 1024, Some("0-7")), ("8-15", 1024, Some("8-15"))], &GB10[3..], &[GB10[1], GB10[4]]] {
            assert_eq!(placed(&machine(groups), None), Err(NoPlacement::OneKind), "{groups:?}");
        }
        // From a tenth on they are two.
        assert_eq!(placed(&machine(&[("0", 922, None), ("1", 1024, None)]), None), Err(NoPlacement::OneKind));
        assert_eq!(placed(&machine(&[("0", 921, None), ("1", 1024, None)]), None), who("1", "1"));
        assert_eq!(placed(&machine(&[]), None), Err(NoPlacement::Unknown));
    }

    /// A container, `taskset` or `CPUAffinity=` of systemd may have left the process a part of the machine.
    /// Which CPUs are fast is a question of all of them.
    #[test]
    fn only_cpus_of_this_process_are_given_out() {
        let gb10 = machine(&GB10);
        for (allowed, want) in [
            ("0-19", who("15-19", "5-9")),
            ("5-9,15-19", who("15-19", "5-9")),
            ("0-6,15-16", who("15-16", "5-6")),
            ("0-14", who("5-9", "5-9")),
            ("15-19", who("15-19", "15-19")),
            ("0-4,10-14", Err(NoPlacement::NotOurs)),
        ] {
            assert_eq!(placed(&gb10, Some(allowed)), want, "{allowed}");
        }
    }

    /// A directory laid out like [`SYSFS`], gone when the test is over.
    struct Sysfs(std::path::PathBuf);

    impl Sysfs {
        fn new(test: &str) -> Sysfs {
            let dir = std::env::temp_dir().join(format!("sparkplug-cpu-affinity-{test}-{}", std::process::id()));
            std::fs::create_dir_all(dir.join("cpufreq")).unwrap();
            Sysfs(dir)
        }

        fn write(&self, cpu: u32, file: &str, text: &str) {
            let path = self.0.join(format!("cpu{cpu}/{file}"));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, format!("{text}\n")).unwrap();
        }
    }

    impl Drop for Sysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_topology_is_read_from_sysfs() {
        let sysfs = Sysfs::new("gb10");
        for (ids, capacity, l3) in GB10 {
            for cpu in set(ids).iter() {
                sysfs.write(cpu, "cpu_capacity", &capacity.to_string());
                sysfs.write(cpu, "cache/index3/shared_cpu_list", l3.unwrap());
                // What the rest is not to be taken for.
                sysfs.write(cpu, "cache/index2/shared_cpu_list", &cpu.to_string());
            }
        }
        let read = Topology::read(&sysfs.0);
        assert_eq!((&read, placed(&read, None)), (&machine(&GB10), who("15-19", "5-9")));
        // One that is offline has no caches, and may have a capacity still.
        for cpu in 15..=19 {
            sysfs.write(cpu, "online", "0");
        }
        sysfs.write(0, "online", "1");
        let read = Topology::read(&sysfs.0);
        assert_eq!((&read, placed(&read, None)), (&machine(&GB10[..3]), who("5-9", "5-9")));
    }

    #[test]
    fn what_sysfs_does_not_say_is_not_guessed() {
        assert_eq!(placed(&Topology::read(Path::new("/nonexistent/cpu")), None), Err(NoPlacement::Unknown));
        let sysfs = Sysfs::new("silent");
        for cpu in 0..4 {
            sysfs.write(cpu, "cache/index3/shared_cpu_list", "0-3");
        }
        assert_eq!(placed(&Topology::read(&sysfs.0), None), Err(NoPlacement::Unknown), "a kernel that does not rate its CPUs");
        for (cpu, capacity) in [(0, "400"), (1, "fast"), (2, "1024"), (3, "1024")] {
            sysfs.write(cpu, "cpu_capacity", capacity);
        }
        sysfs.write(3, "cache/index3/shared_cpu_list", "");
        let read = Topology::read(&sysfs.0);
        assert_eq!(read, machine(&[("0", 400, Some("0-3")), ("2", 1024, Some("0-3")), ("3", 1024, None)]));
        assert_eq!(placed(&read, None), who("2-3", "2-3"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_takes_its_cpus_and_the_ones_it_makes_start_with_them() {
        let ours = allowed().expect("Linux says it");
        let one = CpuSet(ours.iter().take(1).collect());
        let (theirs, wider) = std::thread::scope(|s| {
            let pinned = s.spawn(|| {
                pin_current_thread(&one).unwrap();
                assert_eq!(allowed().as_ref(), Some(&one));
                // A thread made here begins here, and may leave.
                s.spawn(|| {
                    let started_with = allowed();
                    pin_current_thread(&ours).unwrap();
                    (started_with, allowed())
                })
                .join()
                .unwrap()
            });
            pinned.join().unwrap()
        });
        assert_eq!((theirs.as_ref(), wider.as_ref()), (Some(&one), Some(&ours)));
        assert_eq!(allowed(), Some(ours), "nobody else has moved");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cpus_that_are_not_there_change_nothing() {
        let ours = allowed().unwrap();
        // The highest there can be. A machine that has it cannot run this test.
        assert!(!ours.contains(MAX_CPUS - 1));
        std::thread::spawn(move || {
            let refused = pin_current_thread(&set("1023")).unwrap_err();
            assert_eq!((refused.kind(), allowed().as_ref()), (io::ErrorKind::InvalidInput, Some(&ours)));
            // Beside one that is there it is passed over.
            let first = ours.iter().next().unwrap();
            pin_current_thread(&set(&format!("{first},1023"))).unwrap();
            assert_eq!(allowed(), Some(set(&first.to_string())));
        })
        .join()
        .unwrap();
    }
}

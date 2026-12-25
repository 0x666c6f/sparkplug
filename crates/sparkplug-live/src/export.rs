//! The series that only the sampler has, as text for `/metrics`.
//!
//! A sensor that does not exist leaves its series out: not a number would break every sum over it.
use std::borrow::Cow;
use std::fmt::{Display, Write as _};

use crate::anomaly::{Kind, Rules};
use crate::gpu::Sensors;
use crate::host::Process;
use crate::schema::{Memory, Weights};

/// One series: its header, and a line for each value that is known.
fn series<V: Display>(out: &mut String, name: &str, kind: &str, help: &str, lines: impl IntoIterator<Item = (String, Option<V>)>) {
    let mut lines = lines.into_iter().filter_map(|(labels, v)| Some((labels, v?))).peekable();
    if lines.peek().is_none() {
        return;
    }
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    for (labels, v) in lines {
        let _ = writeln!(out, "{name}{labels} {v}");
    }
}

/// The value of a label as it stands between its quotes.
pub(crate) fn quoted(v: &str) -> Cow<'_, str> {
    if v.contains(['\\', '"', '\n']) {
        v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").into()
    } else {
        v.into()
    }
}

/// A series without labels.
fn one<V>(v: Option<V>) -> [(String, Option<V>); 1] {
    [(String::new(), v)]
}

/// What does not change while the server runs.
pub(crate) fn weights(w: &Weights) -> String {
    let mut out = String::new();
    let labels = |component, format| format!("{{component=\"{}\",format=\"{}\"}}", quoted(component), quoted(format));
    let lines = w.components().into_iter().map(|(component, format, bytes)| (labels(component, format), Some(bytes)));
    series(&mut out, "sparkplug_weights_component_bytes", "gauge", "Bytes of the weights by what they are for.", lines);
    out
}

pub(crate) fn render(out: &mut String, m: &Memory, sensors: Option<&Sensors>, p: &Process, rules: &Rules) {
    const GAUGE: &str = "gauge";
    let kinds = |r: &crate::schema::MemoryRow| {
        let id = quoted(&r.id);
        [("reserved", Some(r.reserved_bytes)), ("used", r.used_bytes)].map(|(kind, v)| (format!("{{component=\"{id}\",kind=\"{kind}\"}}"), v))
    };
    series(out, "sparkplug_memory_bytes", GAUGE, "Memory that the server holds, by what it is for.", m.rows.iter().flat_map(kinds));
    let headroom = [("excluded", m.available_bytes), ("included", m.available_bytes.saturating_add(m.swap_free_bytes))];
    let headroom = headroom.map(|(swap, v)| (format!("{{swap=\"{swap}\"}}"), (m.total_bytes > 0).then_some(v)));
    series(out, "sparkplug_memory_headroom_bytes", GAUGE, "Memory that programs can still get, without swap space and with it.", headroom);
    let pressure = m.pressure_avg10.map(|p| p / 100.0);
    series(out, "sparkplug_memory_pressure_ratio", GAUGE, "Share of the last 10 s in which a program waited for memory.", one(pressure));

    if let Some(Sensors { gpu: g, reasons, .. }) = sensors {
        series(out, "sparkplug_gpu_temperature_celsius", GAUGE, "Temperature of the GPU.", one(g.temperature_c));
        series(out, "sparkplug_gpu_power_watts", GAUGE, "Power that the GPU draws.", one(g.power_w));
        series(out, "sparkplug_gpu_utilization_ratio", GAUGE, "Share of the time in which some kernel ran.", one(g.utilization));
        let clocks = [("sm", g.sm_clock_mhz), ("sm_max", g.sm_clock_max_mhz), ("memory", g.memory_clock_mhz)];
        let clocks = clocks.map(|(clock, mhz)| (format!("{{clock=\"{clock}\"}}"), mhz.map(|mhz| mhz as u64 * 1_000_000)));
        series(out, "sparkplug_gpu_clock_hertz", GAUGE, "Clocks of the GPU.", clocks);
        let reasons = reasons.iter().map(|r| (format!("{{reason=\"{r}\"}}"), g.throttle.as_ref().map(|now| now.iter().any(|n| n == r) as u8)));
        series(out, "sparkplug_gpu_throttled", GAUGE, "1 while the GPU holds its clock down for this reason.", reasons);
        series(out, "sparkplug_gpu_other_processes", GAUGE, "Other programs that can compute on the GPU, idle or not.", one(g.other_processes));
    }

    // No process has no memory: `/proc` could not be read.
    if p.resident > 0 {
        series(out, "process_resident_memory_bytes", GAUGE, "Resident memory of the process, mapped files included.", one(Some(p.resident)));
        series(out, "process_virtual_memory_bytes", GAUGE, "Virtual memory of the process.", one(Some(p.virtual_)));
        series(out, "process_cpu_seconds_total", "counter", "User and system time of the process.", one(Some(p.cpu_s)));
        series(out, "process_open_fds", GAUGE, "Open file descriptors.", one(p.open_fds));
        series(out, "process_max_fds", GAUGE, "The most file descriptors that may be open.", one(p.max_fds));
        series(out, "process_start_time_seconds", GAUGE, "When the process started, in seconds since 1970.", one(p.started_unix_s));
        series(out, "process_threads", GAUGE, "Threads of the process.", one(Some(p.threads)));
    }

    let by_kind = |v: &dyn Fn(Kind) -> u64| Kind::ALL.map(|k| (format!("{{kind=\"{}\"}}", k.name()), Some(v(k))));
    series(out, "sparkplug_anomaly_active", GAUGE, "Warnings that are open.", by_kind(&|k| rules.active(k) as u64));
    series(out, "sparkplug_anomalies_total", "counter", "Warnings that have opened.", by_kind(&|k| rules.total(k)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::tests::{gb10, sensor};
    use crate::prom::{sample, Page};
    use crate::schema::{MemoryRow, Place};

    fn memory() -> Memory {
        let row = |id: &str, reserved_bytes, used_bytes| MemoryRow { id: id.into(), place: Place::Device, reserved_bytes, used_bytes };
        Memory {
            total_bytes: 100,
            available_bytes: 40,
            page_cache_bytes: 0,
            dirty_bytes: 0,
            swap_free_bytes: 5,
            pressure_avg10: Some(12.5),
            rows: vec![row("kv", 70, Some(9)), row("artifact_cache", 30, None)],
            slots: vec![],
            unexplained_bytes: None,
            host_trend_bytes_per_h: None,
            vram: None,
        }
    }

    #[test]
    fn every_series_can_be_read_back() {
        let fake = gb10();
        let mut s = sensor(&fake);
        let p = Process { resident: 7, threads: 3, cpu_s: 1.25, open_fds: Some(11), ..Default::default() };
        let mut out = weights(&crate::model::tests::weights());
        render(&mut out, &memory(), Some(&s.read(false)), &p, &Rules::default());
        let mut page = Page::default();
        page.read(&out);
        assert_eq!(page.len(), out.lines().filter(|l| !l.starts_with('#')).count());
        let want = [
            ("sparkplug_weights_component_bytes{component=\"experts\",format=\"W25Q2\"}", 25_367_150_592.0),
            ("sparkplug_memory_bytes{component=\"kv\",kind=\"reserved\"}", 70.0),
            ("sparkplug_memory_bytes{component=\"kv\",kind=\"used\"}", 9.0),
            ("sparkplug_memory_headroom_bytes{swap=\"included\"}", 45.0),
            ("sparkplug_memory_pressure_ratio", 0.125),
            ("sparkplug_gpu_throttled{reason=\"low_clock\"}", 0.0),
            ("process_cpu_seconds_total", 1.25),
            ("process_open_fds", 11.0),
            ("sparkplug_anomaly_active{kind=\"engine_stuck\"}", 0.0),
        ];
        for (key, value) in want {
            assert_eq!(page.get(key), Some(value), "{key}");
        }
        assert_eq!(page.sum("sparkplug_weights_component_bytes"), Some(31_754_837_438.0));
        for gone in ["sparkplug_memory_bytes{component=\"artifact_cache\",kind=\"used\"}", "sparkplug_gpu_clock_hertz{clock=\"memory\"}", "process_max_fds"] {
            assert_eq!(page.get(gone), None, "{gone}");
        }
        // Every series has its help and its type, once, ahead of its lines.
        let mut known = vec![];
        for line in out.lines() {
            match line.strip_prefix("# HELP ") {
                Some(rest) => known.push(rest.split(' ').next().unwrap()),
                None if line.starts_with('#') => assert_eq!(line.split(' ').nth(2), known.last().copied()),
                None => assert_eq!(sample(line).unwrap().0.split('{').next(), known.last().copied()),
            }
        }
        let n = known.len();
        known.sort();
        known.dedup();
        assert_eq!((known.len(), n), (n, 17));
    }

    /// The caller names the files of a plan, and a name may hold anything.
    #[test]
    fn a_name_cannot_break_the_page() {
        let odd = "tables\\\"n\" }\n# 1";
        let mut m = memory();
        m.rows[1] = MemoryRow { id: odd.into(), used_bytes: Some(3), ..m.rows[1].clone() };
        let part = |component: &str, bytes| crate::schema::WeightPart { component: component.into(), block: None, format: odd.into(), tensors: 1, bytes };
        let w = Weights { parts: vec![part("a", 5), part(odd, 7)], ..crate::model::tests::weights() };
        let mut out = weights(&w);
        render(&mut out, &m, None, &Process::default(), &Rules::default());
        let mut page = Page::default();
        page.read(&out);
        assert_eq!(page.len(), out.lines().filter(|l| !l.starts_with('#')).count(), "{out}");
        assert_eq!((page.sum("sparkplug_memory_bytes"), page.sum("sparkplug_weights_component_bytes")), (Some(70.0 + 9.0 + 30.0 + 3.0), Some(12.0)));
        let keys: Vec<String> = page.all().into_keys().filter(|k| k.contains("tables")).collect();
        assert_eq!(keys.len(), 4, "{keys:?}");
        let named = |label: &str| keys.iter().filter(|k| crate::prom::label(k, label).as_deref() == Some(odd)).count();
        assert_eq!((named("component"), named("format")), (3, 2));
    }

    #[test]
    fn a_machine_without_a_gpu_has_no_gpu_series() {
        let mut out = String::new();
        render(&mut out, &memory(), None, &Process::default(), &Rules::default());
        assert!(!out.contains("sparkplug_gpu") && !out.contains("NaN"));
        assert!(!out.contains("process_"), "nor those of a process that cannot be read");
    }

    /// Nobody promises that the figures of the machine are ones that can be added up.
    #[test]
    fn a_headroom_beyond_all_measure_does_not_wrap() {
        let mut out = String::new();
        render(&mut out, &Memory { available_bytes: u64::MAX, ..memory() }, None, &Process::default(), &Rules::default());
        assert!(out.contains(&format!("\nsparkplug_memory_headroom_bytes{{swap=\"included\"}} {}\n", u64::MAX)), "{out}");
    }
}

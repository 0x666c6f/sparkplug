//! The parts that come from the ring of the last spans: `trace.jsonl` and `fault.json`.
use std::fmt::Write;

use serde_json::{json, Value};
use sparkplug_core::telemetry::{span_json, Telemetry};

use crate::{panics, part, unix_time, Part};

/// The spans of `fault.json`.
const LAST: u64 = 64;

/// What `--trace-out` would have written of the spans that are still in the ring, line by line. The records of
/// the requests are not in it: they go to the recorder and are kept nowhere.
///
/// `labels` are what the recorder says besides at the end of its first line, such as the runtime profile.
///
/// Of all parts take this one last, and [`crate::Meta::now`] right after it: [`crate::examine()`] compares the end
/// of the trace with the time of the bundle to find an engine that is stuck. If the clock was set since the start, the
/// first line has the start by the new time and not, as the recorder's, by the old one.
pub fn trace(tel: &Telemetry, labels: &[(&str, &str)]) -> Part {
    let (mut cursor, mut spans) = (0, Vec::with_capacity(tel.ring.capacity()));
    let lost = tel.ring.read_from(&mut cursor, &mut spans);
    let mut s = String::with_capacity(512 + 192 * spans.len());
    let _ = write!(
        s,
        "{{\"type\":\"meta\",\"version\":1,\"clock\":\"us\",\"epoch_unix_us\":{},\"sparkplug\":\"{}\",\"telemetry_enabled\":{}",
        start(tel.epoch_unix_us(), unix_time().as_micros() as u64, tel.now_us()),
        env!("CARGO_PKG_VERSION"),
        tel.enabled()
    );
    for (name, value) in labels {
        let _ = write!(s, ",{}:{}", Value::from(*name), Value::from(*value));
    }
    s.push_str("}\n");
    for span in &spans {
        s.push_str(&span_json(span));
        s.push('\n');
    }
    // As far as it was read. The engine may be writing the next ones.
    let _ = writeln!(s, "{{\"type\":\"end\",\"spans\":{cursor},\"lost\":{lost},\"records_dropped\":{}}}", tel.records_dropped());
    Part { path: part::TRACE, bytes: s.into_bytes() }
}

/// When the telemetry began, by the clock as it goes now. The spans are counted from there by a clock that nobody can set, and
/// that stands still while the machine sleeps, so `noted_us` says little after either.
fn start(noted_us: u64, unix_us: u64, since_us: u64) -> u64 {
    let start = unix_us.saturating_sub(since_us);
    // The two clocks are read one after the other.
    if start.abs_diff(noted_us) < 1_000_000 {
        noted_us
    } else {
        start
    }
}

/// What happened: the error of the engine, the panics that [`crate::count_panics`] has seen, and the last 64
/// spans before the end.
pub fn fault(error: &str, tel: &Telemetry) -> Part {
    let (mut cursor, mut spans) = (tel.ring.written().saturating_sub(LAST), Vec::with_capacity(LAST as usize));
    tel.ring.read_from(&mut cursor, &mut spans);
    let panics = panics::panics();
    let last: Vec<Value> =
        panics.last.iter().map(|p| json!({"where": p.place.name(), "thread": p.thread, "message": p.message, "at": p.at, "unix_ms": p.unix_ms})).collect();
    let panics = json!({"engine": panics.engine, "http": panics.http, "background": panics.background, "last": last});
    let spans: Vec<String> = spans.iter().map(|s| format!("\n  {}", span_json(s))).collect();
    let s = format!("{{\"error\":{},\n \"panics\":{panics},\n \"spans\":[{}]}}\n", Value::from(error), spans.join(","));
    Part { path: part::FAULT, bytes: s.into_bytes() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_begins_by_the_clock_that_dates_the_bundle() {
        const HOUR: u64 = 3_600_000_000;
        let (noted, now) = (1_797_926_400_000_000, 1_797_926_400_000_000 + 2 * HOUR);
        assert_eq!(start(noted, now, 2 * HOUR), noted);
        // Something else ran between the two readings.
        assert_eq!((start(noted, now + 900_000, 2 * HOUR), start(noted, now, 2 * HOUR + 900_000)), (noted, noted));
        // Set forward by a minute, or the machine slept for one; and set back.
        assert_eq!(start(noted, now + 60_000_000, 2 * HOUR), noted + 60_000_000);
        assert_eq!(start(noted, now - 60_000_000, 2 * HOUR), noted - 60_000_000);
        // A machine without a battery for its clock starts in 1970 and is told the time later, or never.
        assert_eq!((start(5_000_000, now, 2 * HOUR), start(5_000_000, 5_000_000 + HOUR, HOUR)), (noted, 5_000_000));
        assert_eq!(start(noted, 0, 2 * HOUR), 0);
    }
}

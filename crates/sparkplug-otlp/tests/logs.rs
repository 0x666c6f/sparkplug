//! What the exporter logs. One test, because the subscriber is the process's.
mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use sparkplug_core::telemetry::{Mode, RequestRecord, SpanKind, Telemetry};
use sparkplug_otlp::{Exporter, ExporterConfig};

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A collector that is away, or refuses the traces, is worth a line when it begins and one when it
/// is back, not one for every batch.
#[test]
fn a_state_is_logged_when_it_begins() {
    let log = Log::default();
    let l = log.clone();
    tracing_subscriber::fmt().with_ansi(false).with_writer(move || l.clone()).init();
    // Away for three attempts, there for a request, refusing three, there again.
    let c = Collector::start(|n| match n {
        0..=2 => answer("503 Service Unavailable", "Retry-After: 0\r\n", ""),
        4..=6 => answer("401 Unauthorized", "", "who are you?"),
        _ => ok(),
    });
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_millis(1), ..ExporterConfig::new(c.address.parse().unwrap()) }).unwrap();
    for request in 0..5 {
        t.span(SpanKind::QueueWait, Mode::LosslessK0, request, 0, std::time::Instant::now(), Duration::from_millis(1), [3, 0, 0, 0]);
        t.finish_request(RequestRecord { request, finish: "cancelled", ..Default::default() });
        // Its two spans are dealt with before the next one, so that each request is a batch.
        wait_for("the request to be dealt with", || t.trace_export.accepted() + t.trace_export.rejected() == 2 * (request + 1));
    }
    x.finish(Duration::from_secs(5));
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert!(lines[0].contains("WARN") && lines[0].contains("no traces delivered") && lines[0].contains("HTTP 503"), "{text}");
    assert!(lines[1].contains("INFO") && lines[1].contains("answers again"), "{text}");
    assert!(lines[2].contains("WARN") && lines[2].contains("refuses the traces") && lines[2].contains("HTTP 401: who are you?"), "{text}");
    assert!(lines.iter().all(|l| l.contains(&format!("http://{}/v1/traces", c.address))), "{text}");
}

//! What the exporter logs. The subscriber is the process's, so each test reads the lines about its own
//! collector.
mod common;

use std::io::Write;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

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

static LOG: LazyLock<Log> = LazyLock::new(|| {
    let log = Log::default();
    let l = log.clone();
    tracing_subscriber::fmt().with_ansi(false).with_max_level(tracing::Level::TRACE).with_writer(move || l.clone()).init();
    log
});

fn text() -> String {
    String::from_utf8(LOG.0.lock().unwrap().clone()).unwrap()
}

fn lines_about(address: &str) -> Vec<String> {
    text().lines().filter(|l| l.contains(&format!("http://{address}/v1/traces"))).map(Into::into).collect()
}

fn config(address: &str) -> ExporterConfig {
    LazyLock::force(&LOG);
    ExporterConfig { interval: Duration::from_millis(1), ..ExporterConfig::new(address.parse().unwrap()) }
}

/// A request that was cancelled in its queue: two spans.
fn serve(t: &Telemetry, request: u64) {
    t.span(SpanKind::QueueWait, Mode::LosslessK0, request, 0, Instant::now(), Duration::from_millis(1), [3, 0, 0, 0]);
    t.finish_request(RequestRecord { request, finish: "cancelled", ..Default::default() });
}

/// Exports so many requests, each in a batch of its own: it is dealt with before the next one.
fn export(cfg: ExporterConfig, requests: u64) {
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), cfg).unwrap();
    for request in 0..requests {
        serve(&t, request);
        wait_for("the request to be dealt with", || t.trace_export.accepted() + t.trace_export.rejected() == 2 * (request + 1));
    }
    x.finish(Duration::from_secs(5));
}

/// A collector that is away, or refuses the traces, is worth a line when it begins and one when it
/// is back, not one for every batch.
#[test]
fn a_state_is_logged_when_it_begins() {
    // Away for three attempts, there for a request, refusing three, there again.
    let c = Collector::start(|n| match n {
        0..=2 => answer("503 Service Unavailable", "Retry-After: 0\r\n", ""),
        4..=6 => answer("401 Unauthorized", "", "who are you?"),
        _ => ok(),
    });
    export(config(&c.address), 5);
    let lines = lines_about(&c.address);
    assert_eq!(lines.len(), 3, "{lines:#?}");
    assert!(lines[0].contains("WARN") && lines[0].contains("no traces delivered") && lines[0].contains("HTTP 503"), "{lines:#?}");
    assert!(lines[1].contains("INFO") && lines[1].contains("answers again"), "{lines:#?}");
    assert!(lines[2].contains("WARN") && lines[2].contains("refuses the traces") && lines[2].contains("HTTP 401: who are you?"), "{lines:#?}");
}

/// What a collector says of the traces it took may be different each time: the first is enough.
#[test]
fn a_partial_success_is_logged_once() {
    let partial = |rejected: usize, n: usize| {
        answer("200 OK", "", &format!("{{\"partialSuccess\":{{\"rejectedSpans\":\"{rejected}\",\"errorMessage\":\"batch {n} is odd\"}}}}"))
    };
    let c = Collector::start(move |n| if n < 3 { partial(0, n) } else { partial(1 + n % 2, n) });
    export(config(&c.address), 6);
    let lines = lines_about(&c.address);
    assert_eq!(lines.len(), 2, "{lines:#?}");
    assert!(lines[0].contains("WARN") && lines[0].contains("with a warning") && lines[0].contains("batch 0 is odd"), "{lines:#?}");
    assert!(
        lines[1].contains("WARN") && lines[1].contains("only a part") && lines[1].contains("rejected=2") && lines[1].contains("batch 3 is odd"),
        "{lines:#?}"
    );
}

/// The counters end with the server, so the log says what was not delivered.
#[test]
fn what_is_lost_at_the_end_is_logged() {
    let address = nobody();
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_secs(3_600), ..config(&address) }).unwrap();
    (0..3).for_each(|request| serve(&t, request));
    x.finish(Duration::from_secs(5));
    let lines = lines_about(&address);
    assert_eq!(lines.len(), 1, "{lines:#?}");
    assert!(lines[0].contains("WARN") && lines[0].contains("not delivered") && lines[0].contains("spans=6") && lines[0].contains("refused"), "{lines:#?}");
}

/// Traces that cannot be built are not delivered either.
#[test]
fn what_the_engine_left_unfinished_is_logged() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), config(&c.address)).unwrap();
    serve(&t, 0);
    for request in 1..=3 {
        t.span(SpanKind::QueueWait, Mode::LosslessK0, request, 0, Instant::now(), Duration::from_millis(1), [3, 0, 0, 0]);
    }
    x.finish(Duration::from_secs(5));
    assert_eq!((t.trace_export.accepted(), t.trace_export.dropped()), (2, 6));
    let lines = lines_about(&c.address);
    assert_eq!(lines.len(), 1, "{lines:#?}");
    assert!(lines[0].contains("WARN") && lines[0].contains("not delivered") && lines[0].contains("spans=6") && lines[0].contains("no record"), "{lines:#?}");
}

/// Nothing breaks off a connection that is being set up, so the exporter may have to end without its sender.
/// What that one still had is not lost in silence.
#[test]
fn what_waits_for_a_connection_at_the_end_is_logged() {
    let address = silence();
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), config(&address)).unwrap();
    serve(&t, 1);
    std::thread::sleep(Duration::from_millis(300)); // the sender has it and waits for the connection
    serve(&t, 2);
    let t0 = Instant::now();
    x.finish(Duration::from_millis(500));
    assert!(t0.elapsed() < Duration::from_secs(5), "one attempt may take ten: {:?}", t0.elapsed());
    let lines = lines_about(&address);
    assert!(!lines.is_empty() && lines.iter().all(|l| l.contains("WARN") && l.contains("not delivered") && l.contains("spans=4")), "{lines:#?}");
}

/// The key to a collector is in no line, whatever the collector does, nor in the configuration when that is
/// printed.
#[test]
fn the_value_of_a_header_is_not_logged() {
    let c = Collector::start(|n| match n {
        0 => answer("503 Service Unavailable", "Retry-After: 0\r\n", ""),
        1 => answer("403 Forbidden", "", ""),
        2 => answer("200 OK", "", "{\"partialSuccess\":{\"rejectedSpans\":\"1\"}}"),
        _ => ok(),
    });
    let mut cfg = config(&c.address);
    cfg.headers.insert("authorization", "Bearer letmein").unwrap();
    let printed = format!("{cfg:?}");
    assert!(printed.contains("authorization") && !printed.contains("letmein"), "{printed}");
    export(cfg, 3);
    assert!(c.posts().len() == 4 && c.posts().iter().all(|p| p.head.contains("\r\nauthorization: Bearer letmein\r\n")));
    assert_eq!(lines_about(&c.address).len(), 3, "{}", text());
    assert!(!text().contains("letmein"), "{}", text());
}

/// A collector that refuses a key may say which one it was. What it says is logged, but for the key.
#[test]
fn a_key_that_the_collector_repeats_is_not_logged() {
    let c = Collector::start(|n| match n {
        0 => answer("503 Service Unavailable", "Retry-After: 0\r\n", "Bearer opensesame has too many requests"),
        1 => answer("401 Unauthorized", "", "{\"message\":\"invalid key: opensesame\"}"),
        2 => answer("307 Temporary Redirect", "Location: https://collector/v1/traces?key=opensesame\r\n", ""),
        // The log takes 300 characters of an answer, and these end in the middle of the key.
        3 => answer("403 Forbidden", "", &format!("{}opensesame", "x".repeat(295))),
        _ => answer("200 OK", "", "{\"partialSuccess\":{\"errorMessage\":\"opensesame expires today\"}}"),
    });
    let mut cfg = config(&c.address);
    cfg.headers.insert("authorization", "Bearer opensesame").unwrap();
    export(cfg, 4);
    let lines = lines_about(&c.address);
    assert_eq!(lines.len(), 5, "{lines:#?}");
    assert!(lines.iter().all(|l| !l.contains("opens")), "{lines:#?}");
    assert!(lines[1].contains("invalid key: ") && lines[2].contains("points to https://collector/v1/traces?key="), "the rest is there: {lines:#?}");
}

/// It may also repeat the key with some characters escaped, as JSON, HTML or a URL has them.
#[test]
fn a_key_that_the_collector_escapes_is_not_logged_either() {
    let c = Collector::start(|n| match n {
        0 => answer("401 Unauthorized", "", r#"{"message":"invalid key: open\u002Bup\/sesame\u003d"}"#),
        1 => answer("307 Temporary Redirect", "Location: https://collector/v1/traces?key=open%2Bup%2Fsesame%3D\r\n", ""),
        2 => answer("403 Forbidden", "", "<p>invalid key: open&#43;up&#x2F;sesame&#61;</p>"),
        _ => ok(),
    });
    let mut cfg = config(&c.address);
    cfg.headers.insert("x-api-key", "open+up/sesame=").unwrap();
    export(cfg, 4);
    let lines = lines_about(&c.address);
    assert_eq!(lines.len(), 3, "{lines:#?}");
    assert!(lines.iter().all(|l| l.contains("***") && !l.contains("open") && !l.contains("sesame")), "{lines:#?}");
}

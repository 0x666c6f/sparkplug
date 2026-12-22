//! OpenTelemetry traces of the requests sparkplug serves (ADR-007): each finished request is one
//! trace, sent to a collector as OTLP over HTTP with JSON. Written by hand on `std`: the protocol
//! is one `POST`, and the payload a page of JSON.
//!
//! **A collector never costs the engine time.** The exporter reads what the engine records anyway,
//! the span ring and one record per finished request, from two threads of its own. One builds
//! the traces, the other talks to the collector. Between them waits a queue of bounded size, which
//! drops the oldest traces when a collector is slow, dead or missing. What is lost is counted
//! (`sparkplug_trace_export_spans_total{result="dropped"}`).
//!
//! ```no_run
//! # use std::{sync::Arc, time::Duration};
//! # use sparkplug_core::telemetry::Telemetry;
//! use sparkplug_otlp::{Exporter, ExporterConfig};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let telemetry = Arc::new(Telemetry::default());
//! let exporter = Exporter::start(telemetry, ExporterConfig::new("127.0.0.1:4318".parse()?))?;
//! // … serve; then, once the engine has stopped:
//! exporter.finish(Duration::from_secs(2));
//! # Ok(())
//! # }
//! ```
mod endpoint;
mod http;
mod trace;

use std::collections::VecDeque;
use std::io;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use sparkplug_core::telemetry::{Telemetry, TraceExport};

pub use endpoint::Endpoint;
use http::Answer;
use trace::{json_string, Ids, Traces};

/// How often the ring is read. It holds 16,384 records, minutes of decoding.
const POLL: Duration = Duration::from_millis(50);
/// Finished requests the engine may be ahead of the exporter.
const MAX_UNREAD: usize = 1_024;
/// Traces go out in requests of about this size.
const BATCH_BYTES: usize = 1 << 20;
/// Waits between two attempts, from the first failure on.
const DELAY: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(30));

/// What to export, and how long to try.
#[derive(Debug, Clone)]
pub struct ExporterConfig {
    pub endpoint: Endpoint,
    /// The resource of every span: `service.name` (`sparkplug`), `service.version` and a random
    /// `service.instance.id`. More may be added, a name replaced.
    pub resource: Vec<(String, String)>,
    /// How long finished traces wait to be sent together.
    pub interval: Duration,
    /// The longest one attempt may take.
    pub timeout: Duration,
    /// How long the same traces are tried before they are given up.
    pub give_up: Duration,
    /// Bytes of traces that may wait for the collector; the oldest go first.
    pub queue_bytes: usize,
    /// The decode steps of a request that become spans: its slowest. The flight record
    /// (`--trace-out`) has them all.
    pub max_steps: usize,
}

impl ExporterConfig {
    pub fn new(endpoint: Endpoint) -> ExporterConfig {
        let mut ids = Ids::default();
        // A random UUID: version 4, variant 1.
        let (a, b) = (ids.next(), ids.next());
        let instance = format!("{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}", a >> 32, a >> 16 & 0xffff, a & 0xfff, 0x8000 | b >> 48 & 0x3fff, b & 0xffff_ffff_ffff);
        let resource = [("service.name", "sparkplug"), ("service.version", env!("CARGO_PKG_VERSION")), ("service.instance.id", &instance)];
        ExporterConfig {
            endpoint,
            resource: resource.map(|(k, v)| (k.to_string(), v.to_string())).into(),
            interval: Duration::from_secs(1),
            timeout: Duration::from_secs(10),
            give_up: Duration::from_secs(300),
            queue_bytes: 16 << 20,
            max_steps: 128,
        }
    }
}

/// A running exporter. Dropping it stops it without sending what is left; see
/// [`Exporter::finish`].
pub struct Exporter {
    stop: Arc<OnceLock<Instant>>,
    collector: Thread,
    /// Ends when the sender thread does.
    done: Receiver<()>,
}

impl Exporter {
    /// Exports the requests submitted from now on. One exporter per engine.
    pub fn start(tel: Arc<Telemetry>, cfg: ExporterConfig) -> io::Result<Exporter> {
        if !tel.enabled() {
            return Err(io::Error::other("telemetry is off, so there are no traces to export"));
        }
        let records = tel.attach_exporter(MAX_UNREAD).ok_or_else(|| io::Error::other("this engine has a trace exporter already"))?;
        let traces = Traces::new(tel.clone(), records, cfg.max_steps);
        let queue = Arc::new(Queue { waiting: Mutex::default(), changed: Condvar::new(), capacity: cfg.queue_bytes });
        let stop = Arc::new(OnceLock::new());
        let (alive, done) = mpsc::channel::<()>();
        let cfg = Arc::new(cfg);
        let (q, c, t) = (queue.clone(), cfg.clone(), tel.clone());
        thread::Builder::new().name("otlp-send".into()).spawn(move || {
            send_all(&q, &c, &t.trace_export);
            drop(alive);
        })?;
        let s = stop.clone();
        let collector = thread::Builder::new().name("otlp-collect".into()).spawn(move || collect_all(traces, &queue, &cfg, &tel.trace_export, &s))?;
        Ok(Exporter { stop, collector: collector.thread().clone(), done })
    }

    /// Sends the traces that are left and stops. Returns after `grace` at the latest, whatever the
    /// collector does; one that does not answer is not waited for a second time.
    pub fn finish(self, grace: Duration) {
        self.halt(grace);
        let _ = self.done.recv_timeout(grace);
    }

    fn halt(&self, grace: Duration) {
        let _ = self.stop.set(Instant::now() + grace);
        self.collector.unpark();
    }
}

impl Drop for Exporter {
    fn drop(&mut self) {
        self.halt(Duration::ZERO);
    }
}

/// Finished traces in one request to the collector.
struct Batch {
    body: String,
    spans: u64,
    made: Instant,
}

/// What waits for the sender.
struct Queue {
    waiting: Mutex<Waiting>,
    changed: Condvar,
    capacity: usize,
}

#[derive(Default)]
struct Waiting {
    batches: VecDeque<Batch>,
    bytes: usize,
    /// Nothing more will come, and nothing may be sent after this time.
    closed: Option<Instant>,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds a batch and drops the oldest ones there is no room for; returns their spans.
    fn push(&self, b: Batch) -> u64 {
        let mut w = self.lock();
        let mut dropped = 0;
        while w.bytes + b.body.len() > self.capacity {
            let Some(old) = w.batches.pop_front() else { break };
            w.bytes -= old.body.len();
            dropped += old.spans;
        }
        w.bytes += b.body.len();
        w.batches.push_back(b);
        self.changed.notify_all();
        dropped
    }

    fn close(&self, until: Instant) {
        self.lock().closed = Some(until);
        self.changed.notify_all();
    }

    /// The oldest batch, once there is one; `None` when the queue is closed and empty.
    fn pop(&self) -> Option<Batch> {
        let mut w = self.lock();
        loop {
            if let Some(b) = w.batches.pop_front() {
                w.bytes -= b.body.len();
                return Some(b);
            }
            if w.closed.is_some() {
                return None;
            }
            w = self.changed.wait(w).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn closed(&self) -> Option<Instant> {
        self.lock().closed
    }

    /// Waits for `delay`, or until the queue is closed.
    fn pause(&self, delay: Duration) {
        let w = self.lock();
        let _ = self.changed.wait_timeout_while(w, delay, |w| w.closed.is_none());
    }
}

fn collect_all(mut traces: Traces, queue: &Queue, cfg: &ExporterConfig, count: &TraceExport, stop: &OnceLock<Instant>) {
    let resource: Vec<String> =
        cfg.resource.iter().map(|(k, v)| format!("{{\"key\":{},\"value\":{{\"stringValue\":{}}}}}", json_string(k), json_string(v))).collect();
    let head = format!(
        "{{\"resourceSpans\":[{{\"resource\":{{\"attributes\":[{}]}},\"scopeSpans\":[{{\"scope\":{{\"name\":\"sparkplug-otlp\",\"version\":\"{}\"}},\"spans\":[",
        resource.join(","),
        env!("CARGO_PKG_VERSION")
    );
    let (mut spans, mut n, mut since) = (String::new(), 0, Instant::now());
    let send = |spans: &mut String, n: &mut u64| {
        let body = format!("{head}{spans}]}}]}}]}}");
        spans.clear();
        count.drop_spans(queue.push(Batch { body, spans: std::mem::take(n), made: Instant::now() }));
    };
    loop {
        // Read first: what finished before `finish` was called is then collected below.
        let stop = stop.get();
        if spans.is_empty() {
            since = Instant::now();
        }
        traces.read();
        while let Some(k) = traces.next(stop.is_some(), &mut spans) {
            n += k;
            if spans.len() >= BATCH_BYTES {
                send(&mut spans, &mut n);
            }
        }
        if !spans.is_empty() && (stop.is_some() || since.elapsed() >= cfg.interval) {
            send(&mut spans, &mut n);
        }
        if let Some(until) = stop {
            return queue.close(*until);
        }
        thread::park_timeout(POLL);
    }
}

fn send_all(queue: &Queue, cfg: &ExporterConfig, count: &TraceExport) {
    let to = &cfg.endpoint;
    let mut ids = Ids::default();
    let mut delay = DELAY.0;
    // What was logged last, so that a state is logged when it begins and not with every batch.
    let (mut unreachable, mut refusal) = (false, String::new());
    while let Some(b) = queue.pop() {
        loop {
            let limit = queue.closed().map_or(cfg.timeout, |until| until.saturating_duration_since(Instant::now()).min(cfg.timeout));
            match http::post(to, &b.body, limit) {
                Answer::Taken { rejected, note } => {
                    let rejected = rejected.min(b.spans);
                    count.accept(b.spans - rejected);
                    count.reject(rejected);
                    if rejected > 0 && refusal != note {
                        tracing::warn!(target: "sparkplug::otlp", collector = %to, rejected, answer = %note, "the trace collector took only a part");
                        refusal = note;
                    }
                    if std::mem::take(&mut unreachable) {
                        tracing::info!(target: "sparkplug::otlp", collector = %to, "the trace collector answers again");
                    }
                    delay = DELAY.0;
                    break;
                }
                Answer::Refused { why } => {
                    count.reject(b.spans);
                    if refusal != why {
                        tracing::warn!(target: "sparkplug::otlp", collector = %to, answer = %why, "the trace collector refuses the traces");
                        refusal = why;
                    }
                    delay = DELAY.0;
                    break;
                }
                Answer::Later { why, after } => {
                    count.fail();
                    if !std::mem::replace(&mut unreachable, true) {
                        tracing::warn!(target: "sparkplug::otlp", collector = %to, reason = %why, "no traces delivered; trying again, the oldest are dropped when too many wait");
                    }
                    if queue.closed().is_some() || b.made.elapsed() >= cfg.give_up {
                        count.drop_spans(b.spans);
                        break;
                    }
                    // Between half and one and a half times the delay, so that many senders do not
                    // come back together.
                    let jitter = 0.5 + ids.next() as f64 / u64::MAX as f64;
                    queue.pause(after.unwrap_or(delay.mul_f64(jitter)).min(cfg.give_up));
                    delay = (delay * 2).min(DELAY.1);
                }
            }
        }
        if unreachable && queue.closed().is_some() {
            // Stopping, and the collector is away: the rest would only fail the same way.
            while let Some(b) = queue.pop() {
                count.drop_spans(b.spans);
            }
        }
    }
}

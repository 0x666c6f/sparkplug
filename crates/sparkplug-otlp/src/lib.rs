//! OpenTelemetry traces of the requests sparkplug serves (ADR-007): each finished request is one
//! trace, sent to a collector as OTLP over HTTP with JSON. Written by hand on `std`: the protocol
//! is one `POST`, and the payload a page of JSON.
//!
//! **A collector never costs the engine time.** The exporter reads what the engine records anyway,
//! the span ring and one record per finished request, from two threads of its own. One builds
//! the traces, the other talks to the collector. Between them waits a queue of bounded size, which
//! drops the oldest traces when a collector is slow, dead or missing. What is lost is counted
//! (`sparkplug_trace_export_spans_total{result="dropped"}`): every span of a trace is accepted, rejected
//! or dropped in the end.
//!
//! **Nor does it cost the collector its rest.** After a failure the exporter waits, whichever traces
//! are next: for as long as the collector says, or about 1 s and twice as long each time, up to 30 s.
//! That time begins with the failure, so traces that come when it is over go out at once.
//! What has piled up goes out in few requests, which begin small and grow as long as they are taken.
//! So a collector that is slow to answer does not fall behind, and one that is back is not overrun.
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
mod headers;
mod http;
mod trace;

use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use sparkplug_core::telemetry::{Telemetry, TraceExport};

pub use endpoint::Endpoint;
pub use headers::Headers;
use http::Answer;
use trace::{json_string, Ids, Traces};

/// How often the ring is read. It holds 16,384 records, minutes of decoding.
const POLL: Duration = Duration::from_millis(50);
/// Finished requests the engine may be ahead of the exporter.
const MAX_UNREAD: usize = 1_024;
/// The most in one request, unless a single trace is longer: what a proxy in front of the collector
/// takes by default.
const BATCH_BYTES: usize = 1 << 20;
/// Waits between two attempts, from the first failure on.
const DELAY: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(30));
/// The shortest and the longest wait a collector gets that names one itself. At "0 seconds" the same
/// megabyte would go out thousands of times a second.
const ASKED: (Duration, Duration) = (Duration::from_millis(100), Duration::from_secs(300));
/// What stands behind the spans of a request.
const TAIL: &str = "]}]}]}";

/// What to export, and how long to try.
#[derive(Debug, Clone)]
pub struct ExporterConfig {
    pub endpoint: Endpoint,
    /// Header fields for every request, such as the key or the tenant that the collector asks for.
    /// They go out in plain text, like everything else.
    pub headers: Headers,
    /// The resource of every span: `service.name` (`sparkplug`), `service.version` and a random
    /// `service.instance.id`. More may be added, a name replaced: the last of a name counts.
    pub resource: Vec<(String, String)>,
    /// How long finished traces wait to be sent together.
    pub interval: Duration,
    /// The longest one attempt may take.
    pub timeout: Duration,
    /// How long the same traces are tried before they are given up.
    pub give_up: Duration,
    /// Bytes of traces that may wait for the collector; the oldest go first. One request always may.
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
            headers: Headers::default(),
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
    queue: Arc<Queue>,
    cfg: Arc<ExporterConfig>,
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
        let queue = Arc::new(Queue::new(cfg.queue_bytes));
        let filler = Filler { queue: queue.clone(), grace: cfg.timeout };
        let stop = Arc::new(OnceLock::new());
        let (alive, done) = mpsc::channel::<()>();
        let cfg = Arc::new(cfg);
        let (q, c, t) = (queue.clone(), cfg.clone(), tel.clone());
        thread::Builder::new().name("otlp-send".into()).spawn(move || {
            send_all(&q, &c, &t.trace_export);
            drop(alive);
        })?;
        let (c, s) = (cfg.clone(), stop.clone());
        let collector = thread::Builder::new().name("otlp-collect".into()).spawn(move || collect_all(traces, &filler, &c, &tel.trace_export, &s))?;
        Ok(Exporter { stop, collector: collector.thread().clone(), queue, cfg, done })
    }

    /// Sends the traces that are left and stops. Returns after `grace` at the latest, whatever the
    /// collector does. One that asks for a moment gets it, if the grace has it; one that does not
    /// answer is not waited for a second time. The log says how many spans were not delivered.
    pub fn finish(self, grace: Duration) {
        // The last attempt ends a little earlier, so that its spans have been counted on return.
        self.halt(grace - (grace / 10).min(Duration::from_millis(100)));
        if self.done.recv_timeout(grace) == Err(RecvTimeoutError::Timeout) {
            // Nothing breaks off the lookup of a name, nor a connection that is being set up. When they
            // end the process may be gone, and the sender with it.
            let spans = self.queue.left();
            if spans > 0 {
                Log::new(&self.cfg.endpoint).lost(spans, "it was not reached in time");
            }
        }
    }

    fn halt(&self, grace: Duration) {
        let _ = self.stop.set(from_now(grace));
        self.collector.unpark();
    }
}

impl Drop for Exporter {
    fn drop(&mut self) {
        self.halt(Duration::ZERO);
    }
}

/// `after` from now. What the clock has no number for is a year away, which is as good as never.
pub(crate) fn from_now(after: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(after).unwrap_or(now + Duration::from_secs(365 * 86_400))
}

/// Traces that finished within one interval.
struct Batch {
    /// Their spans as they stand in a request, separated by commas.
    json: String,
    spans: u64,
    made: Instant,
}

fn spans(batches: &[Batch]) -> u64 {
    batches.iter().map(|b| b.spans).sum()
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
    /// Spans of the batches that the sender is busy with.
    in_hand: u64,
    /// The exporter stops, and nothing may be sent after this time.
    until: Option<Instant>,
    /// Nothing more will come.
    complete: bool,
}

impl Queue {
    fn new(capacity: usize) -> Queue {
        Queue { waiting: Mutex::default(), changed: Condvar::new(), capacity }
    }

    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds a batch and drops the oldest ones there is no room for; returns their spans.
    fn push(&self, b: Batch) -> u64 {
        let mut w = self.lock();
        let mut dropped = 0;
        while w.bytes + b.json.len() > self.capacity {
            let Some(old) = w.batches.pop_front() else { break };
            w.bytes -= old.json.len();
            dropped += old.spans;
        }
        w.bytes += b.json.len();
        w.batches.push_back(b);
        self.changed.notify_all();
        dropped
    }

    /// Nothing may be sent after `until`. The first call counts.
    fn stop(&self, until: Instant) {
        self.lock().until.get_or_insert(until);
        self.changed.notify_all();
    }

    fn until(&self) -> Option<Instant> {
        self.lock().until
    }

    /// Nothing more will come.
    fn close(&self) {
        self.lock().complete = true;
        self.changed.notify_all();
    }

    /// The oldest batch, once there is one, and the next ones as long as `room` bytes hold them all;
    /// `None` when there is none and will not be. Whoever asks has dealt with those before.
    fn pop(&self, room: usize) -> Option<Vec<Batch>> {
        let mut w = self.lock();
        w.in_hand = 0;
        while w.batches.is_empty() {
            if w.complete {
                return None;
            }
            w = self.changed.wait(w).unwrap_or_else(|e| e.into_inner());
        }
        let mut left = room;
        let fits = |b: &&Batch| {
            let fits = b.json.len() <= left;
            left = left.saturating_sub(b.json.len() + 1); // the comma behind it
            fits
        };
        let n = w.batches.iter().take_while(fits).count().max(1);
        let batches: Vec<Batch> = w.batches.drain(..n).collect();
        w.bytes -= batches.iter().map(|b| b.json.len()).sum::<usize>();
        w.in_hand = spans(&batches);
        Some(batches)
    }

    /// Takes back what the last [`Queue::pop`] gave out.
    fn put_back(&self, batches: Vec<Batch>) {
        let mut w = self.lock();
        w.in_hand = 0;
        for b in batches.into_iter().rev() {
            w.bytes += b.json.len();
            w.batches.push_front(b);
        }
    }

    /// Takes out all that is left, and what is still to come; returns its spans.
    fn drain(&self) -> u64 {
        std::iter::from_fn(|| self.pop(usize::MAX)).map(|batches| spans(&batches)).sum()
    }

    /// The spans that have not been dealt with.
    fn left(&self) -> u64 {
        let w = self.lock();
        w.in_hand + w.batches.iter().map(|b| b.spans).sum::<u64>()
    }

    /// Lets `wait` pass before the next attempt. If the exporter is stopped meanwhile, that attempt is
    /// the last chance, and it comes at once. If it was stopped before, the wait has to fit into the
    /// time that is left. `false` when nothing may be sent any more.
    fn pause(&self, wait: Duration) -> bool {
        let w = self.lock();
        let Some(until) = w.until else {
            let (w, _) = self.changed.wait_timeout_while(w, wait, |w| w.until.is_none()).unwrap_or_else(|e| e.into_inner());
            return w.until.is_none_or(|until| until > Instant::now());
        };
        drop(w);
        let fits = until.saturating_duration_since(Instant::now()) > wait;
        if fits {
            thread::sleep(wait);
        }
        fits
    }
}

/// The queue in the hands of the thread that fills it. When that thread is gone, however it ended, and
/// also if it never came to be, nothing more will come. If nobody had stopped it, the sender has this
/// long for the rest.
struct Filler {
    queue: Arc<Queue>,
    grace: Duration,
}

impl Drop for Filler {
    fn drop(&mut self) {
        self.queue.stop(from_now(self.grace));
        self.queue.close();
    }
}

/// What stands before the spans of every request: the resource, in which a name occurs once.
fn head(resource: &[(String, String)]) -> String {
    let counts = |(i, (name, _)): &(usize, &(String, String))| !name.is_empty() && resource[i + 1..].iter().all(|(later, _)| later != name);
    let attribute = |(_, (k, v)): (usize, &(String, String))| format!("{{\"key\":{},\"value\":{{\"stringValue\":{}}}}}", json_string(k), json_string(v));
    let attributes: Vec<String> = resource.iter().enumerate().filter(counts).map(attribute).collect();
    format!(
        "{{\"resourceSpans\":[{{\"resource\":{{\"attributes\":[{}]}},\"scopeSpans\":[{{\"scope\":{{\"name\":\"sparkplug-otlp\",\"version\":\"{}\"}},\"spans\":[",
        attributes.join(","),
        env!("CARGO_PKG_VERSION")
    )
}

fn collect_all(mut traces: Traces, filler: &Filler, cfg: &ExporterConfig, count: &TraceExport, stop: &OnceLock<Instant>) {
    let head = head(&cfg.resource);
    let (mut spans, mut n, mut since) = (String::new(), 0, Instant::now());
    let send = |spans: &str, n: u64| count.drop_spans(filler.queue.push(Batch { json: spans.into(), spans: n, made: Instant::now() }));
    loop {
        // Read first: what finished before `finish` was called is then collected below.
        let stop = stop.get();
        if let Some(until) = stop {
            // The sender hears of it before it gets the last traces: it is to know them for that.
            filler.queue.stop(*until);
        }
        if spans.is_empty() {
            since = Instant::now();
        }
        traces.read();
        loop {
            let before = spans.len();
            let Some(k) = traces.next(stop.is_some(), &mut spans) else { break };
            // The trace that makes the request too long begins the next one, without its comma.
            if before > 0 && spans.len() > before && head.len() + spans.len() + TAIL.len() > BATCH_BYTES {
                send(&spans[..before], std::mem::take(&mut n));
                spans.drain(..=before);
            }
            n += k;
        }
        if !spans.is_empty() && (stop.is_some() || since.elapsed() >= cfg.interval) {
            send(&spans, std::mem::take(&mut n));
            spans.clear();
        }
        if stop.is_some() {
            let spans = traces.unfinished();
            if spans > 0 {
                count.drop_spans(spans);
                Log::new(&cfg.endpoint).lost(spans, "the engine left no record of their requests");
            }
            return;
        }
        thread::park_timeout(POLL);
    }
}

/// What there is to say of a collector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum State {
    /// It does not answer, or only says to come back.
    Away,
    /// It refuses the traces with this status.
    Refuses(u16),
    /// It takes only a part of them.
    TakesPart,
    /// It takes them all, but not without a word.
    Warns,
}

/// A state that comes and goes is not logged more often than this.
const AGAIN: Duration = Duration::from_secs(600);

/// What the log says of the collector: a state when it begins, and not with every batch.
struct Log<'a> {
    to: &'a Endpoint,
    /// The state it is in, if the log says so.
    state: Option<State>,
    /// When each state was logged last.
    last: BTreeMap<State, Instant>,
}

impl Log<'_> {
    fn new(to: &Endpoint) -> Log<'_> {
        Log { to, state: None, last: BTreeMap::new() }
    }

    /// The collector is in `state`. Returns whether that is to be logged.
    fn enter(&mut self, state: State, now: Instant) -> bool {
        if self.state == Some(state) || self.last.get(&state).is_some_and(|last| now.duration_since(*last) < AGAIN) {
            return false;
        }
        self.state = Some(state);
        self.last.insert(state, now);
        true
    }

    fn away(&mut self, why: &str) {
        if self.enter(State::Away, Instant::now()) {
            tracing::warn!(target: "sparkplug::otlp", collector = %self.to, reason = %why, "no traces delivered; trying again, the oldest are dropped when too many wait");
        }
    }

    fn refuses(&mut self, status: u16, why: &str) {
        if self.enter(State::Refuses(status), Instant::now()) {
            tracing::warn!(target: "sparkplug::otlp", collector = %self.to, answer = %why, "the trace collector refuses the traces");
        }
    }

    fn takes(&mut self, rejected: u64, note: Option<&str>) {
        if self.state == Some(State::Away) {
            self.state = None;
            tracing::info!(target: "sparkplug::otlp", collector = %self.to, "the trace collector answers again");
        }
        let Some(note) = note else {
            self.state = None;
            return;
        };
        if rejected > 0 {
            if self.enter(State::TakesPart, Instant::now()) {
                tracing::warn!(target: "sparkplug::otlp", collector = %self.to, rejected, answer = %note, "the trace collector took only a part");
            }
        } else if self.enter(State::Warns, Instant::now()) {
            tracing::warn!(target: "sparkplug::otlp", collector = %self.to, answer = %note, "the trace collector took the traces, with a warning");
        }
    }

    /// The last line there is. By now nobody reads the counters any more.
    fn lost(&self, spans: u64, why: &str) {
        tracing::warn!(target: "sparkplug::otlp", collector = %self.to, reason = %why, spans, "the last traces were not delivered");
    }
}

/// Delivers the batches, the oldest first, until there are no more, or the time for them is over.
///
/// Batches that wait go out together, but none is refused or given up for the company it was in: if their
/// request is not taken, for whatever reason, they are put back, and the oldest goes on alone.
fn send_all(queue: &Queue, cfg: &ExporterConfig, count: &TraceExport) {
    let head = head(&cfg.resource);
    let mut log = Log::new(&cfg.endpoint);
    let mut ids = Ids::default();
    // Until when the collector is left alone, whichever batch is next and however late that comes; and for how
    // long after one more failure.
    let (mut rest, mut delay) = (None, DELAY.0);
    // Why what is left would be lost if this were the end: as the last attempt failed, unless the collector has
    // answered since.
    const STOPPED: &str = "the exporter was stopped";
    let mut why = Cow::Borrowed(STOPPED);
    // The room for several batches in the next request: none, except after a success. Then it is for twice
    // as much, since all that waits at once may be more than gets through in one attempt.
    let mut room = 0;
    while let Some(batches) = queue.pop(std::mem::take(&mut room)) {
        let json: Vec<&str> = batches.iter().map(|b| b.json.as_str()).collect();
        let body = [head.as_str(), &json.join(","), TAIL].concat();
        let spans = spans(&batches);
        loop {
            let wait = rest.take().map_or(Duration::ZERO, |rest: Instant| rest.saturating_duration_since(Instant::now()));
            let mut go_on = queue.pause(wait);
            let mut asked = None;
            if go_on {
                match http::post(&cfg.endpoint, &cfg.headers, &body, cfg.timeout, &|| queue.until()) {
                    Answer::Taken { rejected, note } => {
                        let rejected = rejected.min(spans);
                        count.accept(spans - rejected);
                        count.reject(rejected);
                        log.takes(rejected, note.as_deref());
                        (why, delay) = (STOPPED.into(), DELAY.0);
                        room = (2 * body.len()).min(BATCH_BYTES).saturating_sub(head.len() + TAIL.len());
                        break;
                    }
                    Answer::Refused { status, why: said } => {
                        (why, delay) = (STOPPED.into(), DELAY.0);
                        if batches.len() > 1 {
                            queue.put_back(batches); // it may be their size, or one of them
                            break;
                        }
                        count.reject(spans);
                        log.refuses(status, &said);
                        break;
                    }
                    Answer::Later { why: said, after } => (why, asked) = (said.into(), after),
                    // On the way out nobody waits a second time for a collector that does not answer:
                    // the rest would only fail the same way.
                    Answer::Away { why: said } => (why, go_on) = (said.into(), queue.until().is_none()),
                }
                count.fail();
            }
            if !go_on {
                let lost = spans + queue.drain();
                count.drop_spans(lost);
                return log.lost(lost, &why);
            }
            log.away(&why);
            // Between half and one and a half times the delay, so that many senders do not
            // come back together.
            let jitter = 0.5 + ids.next() as f64 / u64::MAX as f64;
            rest = Some(Instant::now() + asked.map_or(delay.mul_f64(jitter), |asked| asked.clamp(ASKED.0, ASKED.1)));
            delay = (delay * 2).min(DELAY.1);
            if batches.len() > 1 {
                queue.put_back(batches);
                break;
            }
            if batches[0].made.elapsed() >= cfg.give_up {
                count.drop_spans(spans);
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::*;
    use common::{answer, ok, wait_for, Collector, Do};

    fn batch(spans: u64, bytes: usize) -> Batch {
        Batch { json: "x".repeat(bytes), spans, made: Instant::now() }
    }
    /// The spans of each batch that goes into a request with so much room.
    fn pop(q: &Queue, room: usize) -> Vec<u64> {
        q.pop(room).unwrap().iter().map(|b| b.spans).collect()
    }

    #[test]
    fn a_full_queue_drops_its_oldest() {
        let q = Queue::new(100);
        let bytes = || q.lock().bytes;
        assert_eq!([(1, 40), (2, 40), (4, 40), (8, 90)].map(|(spans, bytes)| q.push(batch(spans, bytes))), [0, 0, 1, 6]);
        assert_eq!((q.push(batch(16, 1_000)), q.push(batch(32, 10))), (8, 16), "one that is too long has the queue to itself");
        assert_eq!((bytes(), pop(&q, 0), bytes()), (10, vec![32], 0));
    }

    #[test]
    fn batches_are_taken_together_as_far_as_there_is_room() {
        let q = Queue::new(1_000);
        let bytes = || q.lock().bytes;
        assert_eq!([(1, 40), (2, 40), (4, 90), (8, 10), (16, 10)].map(|(spans, bytes)| q.push(batch(spans, bytes))), [0; 5]);
        let both = q.pop(81).unwrap();
        assert_eq!((spans(&both), q.left(), bytes()), (3, 31, 110), "the two, with a comma between them");
        q.put_back(both);
        assert_eq!((q.left(), bytes()), (31, 190), "as if they had never gone");
        assert_eq!((pop(&q, 80), pop(&q, 0), pop(&q, 80)), (vec![1], vec![2], vec![4]), "the oldest goes, however long it is");
        assert_eq!((pop(&q, usize::MAX), bytes()), (vec![8, 16], 0));
    }

    #[test]
    fn what_is_left_is_what_waits_and_what_the_sender_has() {
        let q = Queue::new(100);
        assert_eq!((q.left(), [1, 2, 4].map(|spans| q.push(batch(spans, 10)))), (0, [0; 3]));
        assert_eq!((q.left(), pop(&q, 0), q.left()), (7, vec![1], 7), "it has not dealt with it yet");
        assert_eq!((pop(&q, 0), q.left()), (vec![2], 6), "but it has when it asks for the next");
        q.close();
        assert_eq!((q.drain(), q.left()), (4, 0));
    }

    /// The sender may give up before the last traces are there. They are lost as well, and counted.
    #[test]
    fn draining_a_queue_waits_for_the_last_traces() {
        let q = Queue::new(100);
        q.push(batch(1, 10));
        q.stop(Instant::now());
        thread::scope(|s| {
            s.spawn(|| {
                thread::sleep(Duration::from_millis(50));
                q.push(batch(2, 10));
                q.close();
            });
            assert_eq!(q.drain(), 3);
        });
        assert_eq!(q.lock().bytes, 0);
    }

    #[test]
    fn a_pause_ends_with_the_exporter_or_has_to_fit_into_what_is_left() {
        let (ms, minute) = (Duration::from_millis, Duration::from_secs(60));
        let q = Queue::new(100);
        let t = Instant::now();
        assert!(q.pause(ms(20)) && t.elapsed() >= ms(20), "nothing happens meanwhile");
        thread::scope(|s| {
            s.spawn(|| {
                thread::sleep(ms(20));
                q.stop(from_now(minute));
            });
            assert!(q.pause(minute), "stopped meanwhile: now or never");
        });
        q.stop(Instant::now());
        assert!(q.pause(ms(20)) && !q.pause(2 * minute), "the first end that was set counts");
        assert!(t.elapsed() < minute, "{:?}", t.elapsed());

        let q = Queue::new(100);
        q.stop(Instant::now());
        assert!(!q.pause(Duration::ZERO), "over");
    }

    /// Batches that come from several threads while others are taken out, put back and dropped: each is
    /// dealt with once, and the queue knows what it holds.
    #[test]
    fn a_queue_loses_nothing_between_threads() {
        let q = Queue::new(2_000);
        let (dropped, taken) = thread::scope(|s| {
            let pushing: Vec<_> = (0..4).map(|_| s.spawn(|| (0..5_000).map(|i| q.push(batch(1, i % 90))).sum::<u64>())).collect();
            let taking = s.spawn(|| {
                let (mut taken, mut n) = (0, 0);
                while let Some(batches) = q.pop(n % 7 * 50) {
                    n += 1;
                    if n % 3 == 0 {
                        q.put_back(batches);
                    } else {
                        taken += spans(&batches);
                    }
                }
                taken
            });
            let dropped: u64 = pushing.into_iter().map(|p| p.join().unwrap()).sum();
            q.close();
            (dropped, taking.join().unwrap())
        });
        assert_eq!((dropped + taken, q.left(), q.lock().bytes), (20_000, 0, 0));
    }

    /// Without this the sender, and whoever waits for it, would wait for a thread that is gone.
    #[test]
    fn a_queue_is_closed_when_the_thread_that_fills_it_breaks_down() {
        let queue = Arc::new(Queue::new(100));
        let filler = Filler { queue: queue.clone(), grace: Duration::from_secs(60) };
        let broken = thread::spawn(move || {
            filler.queue.push(batch(1, 1));
            panic!("on purpose");
        });
        assert!(broken.join().is_err());
        assert!(queue.pop(0).is_some() && queue.pause(Duration::ZERO), "what it left behind may still be sent");
        assert!(queue.pop(0).is_none());
    }

    /// Has so many batches delivered that all wait from the beginning, each with a span that is its number, to a
    /// collector that does `react`. The spans in each request, and how many were accepted, rejected and dropped.
    fn deliver(batches: usize, give_up: Duration, react: impl FnMut(usize) -> Do + Send + 'static) -> (Vec<Vec<usize>>, [u64; 3]) {
        let c = Collector::start(react);
        let cfg = ExporterConfig { give_up, ..ExporterConfig::new(c.address.parse().unwrap()) };
        let (queue, count) = (Queue::new(1 << 20), TraceExport::default());
        for i in 0..batches {
            queue.push(Batch { json: format!("{{\"name\":\"{i:010000}\"}}"), spans: 1, made: Instant::now() });
        }
        queue.close();
        send_all(&queue, &cfg, &count);
        let spans = |body: &str| {
            let body: serde_json::Value = serde_json::from_str(body).unwrap();
            let spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"].as_array().unwrap().clone();
            spans.iter().map(|s| s["name"].as_str().unwrap().parse().unwrap()).collect()
        };
        (c.posts().iter().map(|p| spans(&p.body)).collect(), [count.accepted(), count.rejected(), count.dropped()])
    }
    const MINUTE: Duration = Duration::from_secs(60);

    #[test]
    fn what_has_piled_up_goes_out_in_few_requests() {
        let (requests, counts) = deliver(10, MINUTE, |_| ok());
        assert_eq!(requests, [vec![0], vec![1, 2], vec![3, 4, 5, 6], vec![7, 8, 9]], "each at most twice as long as the one before");
        assert_eq!(counts, [10, 0, 0]);
    }

    /// The longer a request, the sooner it is too long for a collector, and the more there is in it that may be
    /// refused. Only what is refused by itself is lost.
    #[test]
    fn no_batch_is_refused_for_the_others_in_its_request() {
        let (requests, counts) = deliver(9, MINUTE, |n| match n {
            2 => answer("413 Content Too Large", "", ""),
            3 => answer("400 Bad Request", "", ""),
            _ => ok(),
        });
        assert_eq!(requests, [vec![0], vec![1, 2], vec![3, 4, 5, 6], vec![3], vec![4], vec![5, 6], vec![7, 8]]);
        assert_eq!(counts, [8, 1, 0]);
    }

    /// While the collector is away the batches are given up one by one, as slowly as it is tried. The others are
    /// there when it is back.
    #[test]
    fn an_outage_costs_one_batch_at_a_time() {
        let (requests, counts) = deliver(10, Duration::ZERO, |n| match n {
            2..=4 => answer("503 Service Unavailable", "Retry-After: 0\r\n", ""),
            _ => ok(),
        });
        assert_eq!(requests, [vec![0], vec![1, 2], vec![3, 4, 5, 6], vec![3], vec![4], vec![5], vec![6, 7], vec![8, 9]]);
        assert_eq!(counts, [8, 0, 2]);
    }

    /// The rest that a failure gives the collector begins with the failure. Traces that come when it is
    /// over go out at once: at the end of the exporter there may be no time for another rest, and they
    /// would be lost.
    #[test]
    fn a_rest_that_is_over_is_not_given_again() {
        let c = Collector::start(|n| if n == 0 { answer("503 Service Unavailable", "Retry-After: 2\r\n", "") } else { ok() });
        let cfg = ExporterConfig { give_up: Duration::ZERO, ..ExporterConfig::new(c.address.parse().unwrap()) };
        let (queue, count) = (Queue::new(1 << 20), TraceExport::default());
        thread::scope(|s| {
            s.spawn(|| send_all(&queue, &cfg, &count));
            queue.push(batch(1, 1));
            wait_for("the first batch to be given up", || count.dropped() == 1);
            thread::sleep(Duration::from_secs(2));
            queue.stop(from_now(Duration::from_millis(1_900)));
            queue.push(batch(2, 1));
            queue.close();
        });
        assert_eq!((count.accepted(), count.rejected(), count.dropped(), count.failures()), (2, 0, 1, 1));
    }

    /// The last line of the log says what was wrong with the collector, also when the last batches waited
    /// together and have not been tried one by one.
    #[test]
    fn the_last_line_says_what_was_wrong() {
        let c = Collector::start(|n| if n == 0 { ok() } else { answer("503 Service Unavailable", "Retry-After: 3600\r\n", "disk full") });
        let cfg = ExporterConfig::new(c.address.parse().unwrap());
        let (queue, count) = (Queue::new(1 << 20), TraceExport::default());
        for spans in [1, 2, 4] {
            queue.push(batch(spans, 1));
        }
        queue.stop(from_now(MINUTE));
        queue.close();
        let log = Arc::new(Mutex::new(vec![]));
        let to = log.clone();
        let subscriber = tracing_subscriber::fmt().with_ansi(false).with_writer(move || Shared(to.clone())).finish();
        tracing::subscriber::with_default(subscriber, || send_all(&queue, &cfg, &count));
        assert_eq!((c.posts().len(), count.accepted(), count.dropped()), (2, 1, 6));
        let log = String::from_utf8(log.lock().unwrap().clone()).unwrap();
        let last = log.lines().last().unwrap();
        assert!(last.contains("not delivered") && last.contains("HTTP 503: disk full") && last.contains("spans=6"), "{log}");
    }

    /// A log in memory.
    struct Shared(Arc<Mutex<Vec<u8>>>);
    impl io::Write for Shared {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_state_is_logged_once_and_again_after_a_while() {
        let (to, t) = ("collector".parse().unwrap(), Instant::now());
        let mut log = Log::new(&to);
        let mut enter = |state, seconds| log.enter(state, t + Duration::from_secs(seconds));
        assert!(enter(State::Away, 0) && !enter(State::Away, 1) && !enter(State::Away, 100_000), "once, however long it lasts");
        assert!(enter(State::Refuses(401), 100_001) && enter(State::Refuses(403), 100_002), "each status is one of its own");
        assert!(!enter(State::Refuses(401), 100_600) && enter(State::Refuses(401), 100_601), "the two take turns");
    }

    #[test]
    fn no_time_is_too_long() {
        assert!(from_now(Duration::MAX) > Instant::now() + Duration::from_secs(86_400));
    }
}

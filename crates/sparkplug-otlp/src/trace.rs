//! One trace per finished request, from its spans in the telemetry ring and its record, as the
//! JSON of OTLP's `Span` messages.
//!
//! ```text
//! generate              submit → end; a child of the caller's span, if it sent one
//! ├─ queue_wait
//! ├─ restore
//! ├─ prefill_chunk …
//! ├─ first_token
//! └─ decode             first step → last step
//!    └─ decode_step …   the slowest ones of a long answer
//! ```
//!
//! Attributes have the names of the flight record (`--trace-out`), behind `sparkplug.`.
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::hash::{BuildHasher, RandomState};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sparkplug_core::telemetry::{Field, RequestRecord, Span, SpanKind, Telemetry, TraceContext};

/// Contexts kept for requests that have not started. One cancelled in the queue never does.
const MAX_CALLERS: usize = 4_096;
/// Requests kept whose record is not there. The engine runs 16 at once; more have lost theirs.
const MAX_OPEN: usize = 256;

// `SpanKind` and `Status.StatusCode` of the OTLP protocol.
const INTERNAL: u8 = 1;
const SERVER: u8 = 2;
const ERROR: u8 = 2;
// `Span.flags`: the W3C sampled bit, and what is known of the parent's side of the network.
const SAMPLED: u32 = 0x001;
const HAS_IS_REMOTE: u32 = 0x100;
const IS_REMOTE: u32 = 0x200;

pub(crate) struct Traces {
    tel: Arc<Telemetry>,
    records: Receiver<RequestRecord>,
    /// How far the ring has been read.
    cursor: u64,
    read: Vec<Span>,
    callers: BTreeMap<u64, TraceContext>,
    open: BTreeMap<u64, Open>,
    /// Finished requests, each with how far the ring must have been read to hold all its spans.
    finished: VecDeque<(u64, RequestRecord)>,
    max_steps: usize,
    ids: Ids,
}

/// The spans of a request that has not finished.
#[derive(Default)]
struct Open {
    caller: Option<TraceContext>,
    /// All but the decode steps.
    phases: Vec<Span>,
    /// At least the slowest `max_steps`.
    steps: Vec<Span>,
    /// Start of the first step and end of the last.
    decode: Option<(u64, u64)>,
    /// From submit to end, once the request is over.
    whole: Option<(u64, u64)>,
}

impl Traces {
    /// Traces of the requests submitted from here on.
    pub(crate) fn new(tel: Arc<Telemetry>, records: Receiver<RequestRecord>, max_steps: usize) -> Traces {
        let cursor = tel.ring.written();
        Traces {
            tel,
            records,
            cursor,
            read: vec![],
            callers: BTreeMap::new(),
            open: BTreeMap::new(),
            finished: VecDeque::new(),
            max_steps,
            ids: Ids::default(),
        }
    }

    /// Takes over what the engine recorded since the last call.
    pub(crate) fn read(&mut self) {
        // The records first: the engine puts a request's spans into the ring before it sends its
        // record. The ring may still have to be read further than now, because a reader waits for
        // an entry another thread is writing.
        while let Ok(r) = self.records.try_recv() {
            self.finished.push_back((self.tel.ring.written(), r));
        }
        // Between the two, because any number of requests may have ended since the last call: what is
        // open and has no record by now will not get one, unless it is still running.
        self.forget_lost();
        let mut read = std::mem::take(&mut self.read);
        let lost = self.tel.ring.read_from(&mut self.cursor, &mut read);
        self.tel.trace_export.drop_spans(lost);
        read.drain(..).for_each(|s| self.take(s));
        self.read = read;
    }

    /// Appends the trace of the next finished request to `out`, its spans separated by commas, and
    /// returns their number. `None` when there is no other whose spans have all been read; with
    /// `last` it is written with those that have.
    pub(crate) fn next(&mut self, last: bool, out: &mut String) -> Option<u64> {
        let (end, _) = self.finished.front()?;
        if !last && *end > self.cursor {
            return None;
        }
        let (_, r) = self.finished.pop_front()?;
        Some(self.write(&r, out))
    }

    /// The spans of the requests that have no record. When nobody reads on they are lost: their requests still
    /// run, or the engine broke down, or it had no room for the record.
    pub(crate) fn unfinished(&self) -> u64 {
        self.open.values().map(|open| open.spans(self.max_steps)).sum()
    }

    /// Gives up requests without a record, down to as many as may be open. The oldest that have ended go
    /// first, because the oldest of all may be a long answer that is still running.
    fn forget_lost(&mut self) {
        let mut excess = self.open.len().saturating_sub(MAX_OPEN + self.finished.len());
        if excess == 0 {
            return;
        }
        let with_record: BTreeSet<u64> = self.finished.iter().map(|(_, r)| r.request).collect();
        let (max_steps, mut lost) = (self.max_steps, 0);
        for running_too in [false, true] {
            self.open.retain(|id, open| {
                let goes = excess > 0 && (running_too || open.whole.is_some()) && !with_record.contains(id);
                if goes {
                    excess -= 1;
                    lost += open.spans(max_steps);
                }
                !goes
            });
        }
        self.tel.trace_export.drop_spans(lost);
    }

    fn take(&mut self, s: Span) {
        if let Some(caller) = s.trace_context() {
            // An id of zeros is none, and whoever receives a span with one throws it away.
            if caller.trace_id != 0 && caller.span_id != 0 {
                self.callers.insert(s.request, caller);
            }
            if self.callers.len() > MAX_CALLERS {
                self.callers.pop_first();
            }
            return;
        }
        match s.kind {
            // A tick belongs to every request that decodes in it; what a request asked for is in its record.
            SpanKind::BatchStep | SpanKind::Submitted => return,
            SpanKind::Finished => {
                match self.open.get_mut(&s.request) {
                    Some(open) => open.whole = Some((s.start_us, end(&s))),
                    // It never ran: it has no record, and so no trace.
                    None => _ = self.callers.remove(&s.request),
                }
                return;
            }
            _ => {}
        }
        let callers = &mut self.callers;
        let open = self.open.entry(s.request).or_insert_with(|| Open { caller: callers.remove(&s.request), ..Default::default() });
        if open.caller.is_none_or(|c| c.sampled) {
            open.take(s, self.max_steps);
        }
    }

    /// Writes the trace of a finished request; returns its number of spans.
    fn write(&mut self, r: &RequestRecord, out: &mut String) -> u64 {
        let Some(mut open) = self.open.remove(&r.request) else { return 0 };
        if open.caller.is_some_and(|c| !c.sampled) {
            return 0; // the caller decided for the whole trace
        }
        open.keep_slowest(self.max_steps);
        open.steps.sort_unstable_by_key(|s| s.start_us);
        // The whole of it as well: if the ring ran over, the spans it began with are gone.
        let times = || open.phases.iter().map(|s| (s.start_us, end(s))).chain(open.decode).chain(open.whole);
        let (Some(start), Some(end)) = (times().map(|t| t.0).min(), times().map(|t| t.1).max()) else { return 0 };
        // The telemetry's clock is monotonic. Its distance to the wall clock is taken now, not when
        // the engine started: the wall clock may have been set since, as after a boot without network.
        let wall = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        let trace_id = open.caller.map_or_else(|| (self.ids.next() as u128) << 64 | self.ids.next() as u128, |c| c.trace_id);
        let mut w = Writer { out, trace_id, epoch_us: wall.saturating_sub(self.tel.now_us()), ids: &mut self.ids, spans: 0 };

        use Value::{Double, Int, Ints, Str};
        let root = w.span(
            Head {
                parent: open.caller.map(|c| c.span_id),
                flags: SAMPLED | HAS_IS_REMOTE | if open.caller.is_some() { IS_REMOTE } else { 0 },
                name: "generate",
                kind: SERVER,
                time: (start, end),
                failed: r.finish == "failed",
            },
            [
                ("request", Int(r.request)),
                ("slot", Int(r.slot as u64)),
                ("mode", Str(r.mode.name())),
                ("finish", Str(r.finish)),
                ("prompt_tokens", Int(r.prompt_tokens as u64)),
                ("cached_tokens", Int(r.cached_tokens as u64)),
                ("cache", Str(r.cache.name())),
                ("completion_tokens", Int(r.completion_tokens as u64)),
                ("ttft_us", Int(r.ttft_us)),
                ("tpot_us", Int(r.tpot_us)),
                ("mean_a", Double(r.mean_a)),
                ("k_requested", Int(r.k_requested as u64)),
                ("k_effective_max", Int(r.k_effective_max as u64)),
                ("max_batch", Int(r.max_batch as u64)),
                ("kv_bytes", Int(r.kv_bytes)),
            ],
        );
        for s in &open.phases {
            w.child(root, s);
        }
        if let Some(time) = open.decode {
            let decode = w.span(
                Head { parent: Some(root), flags: SAMPLED | HAS_IS_REMOTE, name: "decode", kind: INTERNAL, time, failed: false },
                [
                    ("decode_steps", Int(r.decode_steps as u64)),
                    ("decode_steps_exported", Int(open.steps.len() as u64)),
                    ("step_us.p50", Int(r.step_us.p50)),
                    ("step_us.p99", Int(r.step_us.p99)),
                    ("step_us.max", Int(r.step_us.max)),
                    ("itl_us.p50", Int(r.itl_us.p50)),
                    ("itl_us.p99", Int(r.itl_us.p99)),
                    ("itl_us.max", Int(r.itl_us.max)),
                    ("mtp.drafted", Ints(&r.mtp_drafted)),
                    ("mtp.accepted", Ints(&r.mtp_accepted)),
                ],
            );
            for s in &open.steps {
                w.child(decode, s);
            }
        }
        w.spans
    }
}

impl Open {
    fn take(&mut self, s: Span, max_steps: usize) {
        if s.kind != SpanKind::DecodeStep {
            self.phases.push(s);
            return;
        }
        let end = end(&s);
        self.decode = Some(self.decode.map_or((s.start_us, end), |(a, b)| (a.min(s.start_us), b.max(end))));
        self.steps.push(s);
        if self.steps.len() >= max_steps.max(32).saturating_mul(2) {
            self.keep_slowest(max_steps);
        }
    }

    fn keep_slowest(&mut self, n: usize) {
        if self.steps.len() > n {
            self.steps.select_nth_unstable_by_key(n, |s| (Reverse(s.dur_us), s.start_us));
            self.steps.truncate(n);
        }
    }

    /// The spans its trace would have: `generate`, `decode` and what is in them. None if the caller
    /// does not sample.
    fn spans(&self, max_steps: usize) -> u64 {
        let within = self.phases.len() + self.steps.len().min(max_steps) + self.decode.iter().len();
        if within == 0 {
            0
        } else {
            1 + within as u64
        }
    }
}

/// The end of a span on the telemetry's clock.
fn end(s: &Span) -> u64 {
    s.start_us.saturating_add(s.dur_us)
}

/// Random ids, none of them 0: the operating system seeds the hash keys of a process.
#[derive(Default)]
pub(crate) struct Ids {
    keys: RandomState,
    n: u64,
}

impl Ids {
    pub(crate) fn next(&mut self) -> u64 {
        loop {
            self.n += 1;
            match self.keys.hash_one(self.n) {
                0 => {}
                id => return id,
            }
        }
    }
}

enum Value<'a> {
    Int(u64),
    Double(f64),
    Str(&'a str),
    Ints(&'a [u32]),
}

/// A span but for its ids and attributes.
struct Head {
    parent: Option<u64>,
    flags: u32,
    name: &'static str,
    kind: u8,
    /// Start and end on the telemetry's clock.
    time: (u64, u64),
    failed: bool,
}

/// Writes the spans of one trace.
struct Writer<'a> {
    out: &'a mut String,
    trace_id: u128,
    /// The Unix time of the telemetry clock's 0.
    epoch_us: u64,
    ids: &'a mut Ids,
    spans: u64,
}

impl Writer<'_> {
    /// Returns the new span's id.
    fn span<'v>(&mut self, h: Head, attributes: impl IntoIterator<Item = (&'v str, Value<'v>)>) -> u64 {
        let id = self.ids.next();
        self.spans += 1;
        let o = &mut *self.out;
        if !o.is_empty() {
            o.push(',');
        }
        // Ids are hex, 64-bit integers decimal strings and enums numbers in OTLP's JSON. A value it has no
        // room for would have the collector refuse every trace in the request.
        let _ = write!(o, "{{\"traceId\":\"{:032x}\",\"spanId\":\"{id:016x}\"", self.trace_id);
        if let Some(parent) = h.parent {
            let _ = write!(o, ",\"parentSpanId\":\"{parent:016x}\"");
        }
        let ns = |us: u64| self.epoch_us.saturating_add(us).saturating_mul(1_000);
        let _ = write!(
            o,
            ",\"flags\":{},\"name\":\"{}\",\"kind\":{},\"startTimeUnixNano\":\"{}\",\"endTimeUnixNano\":\"{}\",\"attributes\":[",
            h.flags,
            h.name,
            h.kind,
            ns(h.time.0),
            ns(h.time.1)
        );
        for (i, (name, v)) in attributes.into_iter().enumerate() {
            let _ = write!(o, "{}{{\"key\":\"sparkplug.{name}\",\"value\":{{", if i > 0 { "," } else { "" });
            let _ = match v {
                Value::Int(n) => write!(o, "\"intValue\":\"{}\"", n.min(i64::MAX as u64)),
                Value::Double(x) if x.is_finite() => write!(o, "\"doubleValue\":{x}"),
                Value::Double(x) if x.is_nan() => write!(o, "\"doubleValue\":\"NaN\""),
                Value::Double(x) => write!(o, "\"doubleValue\":\"{}Infinity\"", if x < 0.0 { "-" } else { "" }),
                Value::Str(s) => write!(o, "\"stringValue\":{}", json_string(s)),
                Value::Ints(ns) => {
                    let values: Vec<String> = ns.iter().map(|n| format!("{{\"intValue\":\"{n}\"}}")).collect();
                    write!(o, "\"arrayValue\":{{\"values\":[{}]}}", values.join(","))
                }
            };
            o.push_str("}}");
        }
        o.push(']');
        if h.failed {
            let _ = write!(o, ",\"status\":{{\"code\":{ERROR}}}");
        }
        o.push('}');
        id
    }

    /// A span of the ring.
    fn child(&mut self, parent: u64, s: &Span) {
        let head =
            Head { parent: Some(parent), flags: SAMPLED | HAS_IS_REMOTE, name: s.kind.name(), kind: INTERNAL, time: (s.start_us, end(s)), failed: false };
        let value = |f| match f {
            Field::Int(n) => Value::Int(n),
            Field::Name(n) => Value::Str(n),
        };
        self.span(head, s.fields().into_iter().map(|(name, f)| (name, value(f))));
    }
}

/// A JSON string, quotes included.
pub(crate) fn json_string(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' | '\\' => o.extend(['\\', c]),
            c if c < ' ' => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::telemetry::{Mode, StepShapeWord, TelemetryConfig};
    use std::time::{Duration, Instant};

    /// The engine goes on while the ring is read, so the last span of a request may be seen one call before
    /// its record. Of 8,000 requests that end at once 1,024 records arrive: those are written, as many as may
    /// be open stay, and the others are lost.
    #[test]
    fn a_record_that_comes_after_the_spans_is_not_taken_for_lost() {
        let tel = Arc::new(Telemetry::default());
        let mut traces = Traces::new(tel.clone(), tel.attach_exporter(1_024).unwrap(), 128);
        for request in 0..8_000 {
            for kind in [SpanKind::QueueWait, SpanKind::Finished] {
                tel.span(kind, Mode::LosslessK0, request, 0, Instant::now(), Duration::ZERO, [0; 4]);
            }
        }
        traces.read();
        let mut out = String::new();
        assert_eq!(traces.next(false, &mut out), None);
        (0..8_000).for_each(|request| tel.finish_request(RequestRecord { request, ..Default::default() }));
        traces.read();
        let written: u64 = std::iter::from_fn(|| traces.next(false, &mut out)).sum();
        assert_eq!((written, traces.open.len(), tel.trace_export.dropped()), (2 * 1_024, MAX_OPEN, 2 * (8_000 - 1_024 - MAX_OPEN as u64)));
        assert!(traces.open.keys().all(|id| *id >= 8_000 - MAX_OPEN as u64), "the newest are kept");
    }

    /// The ring keeps the newest spans. When the first ones of a request are gone, its trace still begins
    /// when it was submitted.
    #[test]
    fn a_trace_begins_with_its_request_whatever_the_ring_has_lost() {
        let tel = Arc::new(Telemetry::new(TelemetryConfig { ring_capacity: 4, ..Default::default() }));
        let mut traces = Traces::new(tel.clone(), tel.attach_exporter(4).unwrap(), 128);
        let (t0, ms) = (Instant::now(), Duration::from_millis);
        tel.span(SpanKind::QueueWait, Mode::LosslessK0, 1, 0, t0, ms(10), [3, 0, 0, 0]);
        (1..=5).for_each(|i| tel.step(Mode::LosslessK0, 1, 0, t0 + ms(10) * i, ms(10), 0, StepShapeWord::default(), 0));
        tel.span(SpanKind::Finished, Mode::LosslessK0, 1, 0, t0, ms(70), [0; 4]);
        tel.finish_request(RequestRecord { request: 1, ..Default::default() });
        traces.read();
        let mut out = String::new();
        assert_eq!((traces.next(false, &mut out), tel.trace_export.dropped()), (Some(5), 3), "generate, decode and the last three steps");
        let spans: serde_json::Value = serde_json::from_str(&format!("[{out}]")).unwrap();
        let ns = |i: usize, k: &str| spans[i][k].as_str().unwrap().parse::<u64>().unwrap();
        let took = |i| (ns(i, "endTimeUnixNano") - ns(i, "startTimeUnixNano")) / 1_000_000;
        assert_eq!((&spans[0]["name"], took(0), &spans[1]["name"], took(1)), (&"generate".into(), 70, &"decode".into(), 30));
        assert_eq!(traces.unfinished(), 0);
    }

    /// The encoding to the letter: names in camel case, ids in hex with all their zeros, integers of 64
    /// bits as text, enums and integers of 32 bits as numbers.
    #[test]
    fn a_span_is_written_as_the_protocol_has_it() {
        let (mut out, mut ids) = (String::new(), Ids::default());
        let mut w = Writer { out: &mut out, trace_id: 0xab, epoch_us: 1_700_000_000_000_000, ids: &mut ids, spans: 0 };
        let head = |parent, failed| Head { parent, flags: SAMPLED | HAS_IS_REMOTE | IS_REMOTE, name: "generate", kind: SERVER, time: (5, 12), failed };
        let attributes = [
            ("int", Value::Int(7)),
            ("most", Value::Int(u64::MAX)),
            ("double", Value::Double(0.5)),
            ("minus", Value::Double(-0.0)),
            ("none", Value::Double(f64::NAN)),
            ("text", Value::Str("a \"b\"\n")),
            ("list", Value::Ints(&[1, u32::MAX])),
            ("empty", Value::Ints(&[])),
        ];
        let first = w.span(head(Some(0xcd), true), attributes);
        let second = w.span(head(None, false), std::iter::empty());
        assert_eq!(w.spans, 2);
        let common = r#""flags":769,"name":"generate","kind":2,"startTimeUnixNano":"1700000000000005000","endTimeUnixNano":"1700000000000012000""#;
        let attributes = [
            r#"{"key":"sparkplug.int","value":{"intValue":"7"}}"#,
            r#"{"key":"sparkplug.most","value":{"intValue":"9223372036854775807"}}"#,
            r#"{"key":"sparkplug.double","value":{"doubleValue":0.5}}"#,
            r#"{"key":"sparkplug.minus","value":{"doubleValue":-0}}"#,
            r#"{"key":"sparkplug.none","value":{"doubleValue":"NaN"}}"#,
            r#"{"key":"sparkplug.text","value":{"stringValue":"a \"b\"\u000a"}}"#,
            r#"{"key":"sparkplug.list","value":{"arrayValue":{"values":[{"intValue":"1"},{"intValue":"4294967295"}]}}}"#,
            r#"{"key":"sparkplug.empty","value":{"arrayValue":{"values":[]}}}"#,
        ]
        .join(",");
        let trace = r#""traceId":"000000000000000000000000000000ab""#;
        let one =
            format!(r#"{{{trace},"spanId":"{first:016x}","parentSpanId":"00000000000000cd",{common},"attributes":[{attributes}],"status":{{"code":2}}}}"#);
        assert_eq!(out, format!(r#"{one},{{{trace},"spanId":"{second:016x}",{common},"attributes":[]}}"#));
    }

    /// Neither the end of time nor a clock from before 1970 makes a number that does not fit, or an end
    /// before its start.
    #[test]
    fn no_time_is_out_of_range() {
        for (epoch_us, time, want) in [
            (0, (0, 0), ("0", "0")),
            (0, (3, 4), ("3000", "4000")),
            (u64::MAX / 1_000, (0, 1), ("18446744073709551000", "18446744073709551615")),
            (u64::MAX, (u64::MAX - 1, u64::MAX), ("18446744073709551615", "18446744073709551615")),
        ] {
            let (mut out, mut ids) = (String::new(), Ids::default());
            let mut w = Writer { out: &mut out, trace_id: 1, epoch_us, ids: &mut ids, spans: 0 };
            w.span(Head { parent: None, flags: 0, name: "decode", kind: INTERNAL, time, failed: false }, std::iter::empty());
            let span: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!((span["startTimeUnixNano"].as_str().unwrap(), span["endTimeUnixNano"].as_str().unwrap()), want);
        }
        let last = Span { kind: SpanKind::Restore, mode: 0, slot: 0, request: 1, start_us: u64::MAX - 1, dur_us: u64::MAX, args: [0; 4] };
        assert_eq!(end(&last), u64::MAX);
    }

    #[test]
    fn a_json_string_is_read_as_it_was() {
        let control: String = (0..0x20u8).chain([0x7f]).map(char::from).collect();
        for s in ["", "plain", "a \"quoted\\\" name", &control, "é ü 漢字 🚀 \u{85} \u{2028} \u{feff} \u{ffff}", "\\u0041", "</script>"] {
            assert_eq!(serde_json::from_str::<String>(&json_string(s)).unwrap(), s, "{s:?}");
        }
    }

    #[test]
    fn ids_are_neither_zero_nor_twice_the_same() {
        let (mut a, mut b) = (Ids::default(), Ids::default());
        let ids: std::collections::HashSet<u64> = (0..1_000).flat_map(|_| [a.next(), b.next()]).collect();
        assert!(ids.len() == 2_000 && !ids.contains(&0));
    }
}

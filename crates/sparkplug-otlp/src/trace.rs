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
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::hash::{BuildHasher, RandomState};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sparkplug_core::telemetry::{Field, RequestRecord, Span, SpanKind, Telemetry, TraceContext};

/// Contexts kept for requests that have not started. One cancelled in the queue never does.
const MAX_CALLERS: usize = 4_096;
/// Requests kept without their record. The engine runs 16 at once; more have lost theirs.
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
    /// End of the request.
    end: Option<u64>,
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

    fn take(&mut self, s: Span) {
        if let Some(caller) = s.trace_context() {
            self.callers.insert(s.request, caller);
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
                    Some(open) => open.end = Some(s.start_us + s.dur_us),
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
        if self.open.len() > MAX_OPEN {
            self.open.pop_first();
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
        let times = || open.phases.iter().map(|s| (s.start_us, s.start_us + s.dur_us)).chain(open.decode).chain(open.end.map(|end| (end, end)));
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
        let end = s.start_us + s.dur_us;
        self.decode = Some(self.decode.map_or((s.start_us, end), |(a, b)| (a.min(s.start_us), b.max(end))));
        self.steps.push(s);
        if self.steps.len() >= 2 * max_steps.max(32) {
            self.keep_slowest(max_steps);
        }
    }

    fn keep_slowest(&mut self, n: usize) {
        if self.steps.len() > n {
            self.steps.select_nth_unstable_by_key(n, |s| (Reverse(s.dur_us), s.start_us));
            self.steps.truncate(n);
        }
    }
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
        // Ids are hex, 64-bit integers decimal strings and enums numbers in OTLP's JSON.
        let _ = write!(o, "{{\"traceId\":\"{:032x}\",\"spanId\":\"{id:016x}\"", self.trace_id);
        if let Some(parent) = h.parent {
            let _ = write!(o, ",\"parentSpanId\":\"{parent:016x}\"");
        }
        let ns = |us: u64| (self.epoch_us + us) as u128 * 1_000;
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
                Value::Int(n) => write!(o, "\"intValue\":\"{n}\""),
                Value::Double(x) => write!(o, "\"doubleValue\":{x}"),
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
        let head = Head {
            parent: Some(parent),
            flags: SAMPLED | HAS_IS_REMOTE,
            name: s.kind.name(),
            kind: INTERNAL,
            time: (s.start_us, s.start_us + s.dur_us),
            failed: false,
        };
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

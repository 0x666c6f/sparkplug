//! What a trace of a request needs from the telemetry (ADR-007): the caller's trace context, the
//! fields of a span by name, and the counters of the exporter. The exporter itself, which turns
//! the span ring and the request records into OpenTelemetry traces, is `sparkplug-otlp`.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;

use super::ring::{
    RestoreNote, RestoreSource, Span, SpanKind, StepNote, StepShapeWord, SUBMITTED_CONSTRAINED, SUBMITTED_IGNORE_EOS, SUBMITTED_LOGPROBS, SUBMITTED_STREAM,
};
use super::Ending;

/// The caller's span a request belongs to, as the `traceparent` header of W3C Trace Context names
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceContext {
    /// Never 0.
    pub trace_id: u128,
    /// The caller's span; never 0.
    pub span_id: u64,
    /// The caller records its side of the trace.
    pub sampled: bool,
}

impl TraceContext {
    /// The value of a `traceparent` header, `00-<trace id>-<span id>-<flags>` in lower-case hex.
    /// `None` for a value the recommendation says to ignore. A version above 00 may carry more
    /// after the flags; what it adds is not read.
    pub fn parse(value: &[u8]) -> Option<TraceContext> {
        const LEN: usize = 55;
        let version = hex(value.get(..2)?)?;
        let more = match value.get(LEN) {
            None => value.len() == LEN,
            Some(&next) => version > 0 && next == b'-',
        };
        let dashes = [2, 35, 52].iter().all(|&i| value.get(i) == Some(&b'-'));
        if version == 0xff || !more || !dashes {
            return None;
        }
        let (trace_id, span_id, flags) = (hex(&value[3..35])?, hex(&value[36..52])? as u64, hex(&value[53..LEN])?);
        (trace_id != 0 && span_id != 0).then_some(TraceContext { trace_id, span_id, sampled: flags & 1 != 0 })
    }

    /// From the values of every `traceparent` field of a request's header. Two of them do not say
    /// which is the caller's, so neither counts.
    pub fn from_headers<'a>(mut values: impl Iterator<Item = &'a [u8]>) -> Option<TraceContext> {
        let first = values.next()?;
        match values.next() {
            None => TraceContext::parse(first),
            Some(_) => None,
        }
    }

    pub(super) fn to_args(self) -> [u64; 4] {
        [(self.trace_id >> 64) as u64, self.trace_id as u64, self.span_id, self.sampled as u64]
    }
}

/// Lower-case hex digits as a number.
fn hex(digits: &[u8]) -> Option<u128> {
    digits.iter().try_fold(0u128, |n, d| {
        let v = match d {
            b'0'..=b'9' => d - b'0',
            b'a'..=b'f' => d - b'a' + 10,
            _ => return None,
        };
        Some(n << 4 | v as u128)
    })
}

/// The value of a field of a span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Int(u64),
    Name(&'static str),
}

/// The fields of a [`StepNote`] that say something.
fn on_the_way(n: StepNote) -> impl Iterator<Item = (&'static str, Field)> {
    let graph = (n.graph_us > 0).then_some(("graph_us", Field::Int(n.graph_us)));
    graph.into_iter().chain(n.waited.then_some(("client_waited", Field::Int(1))))
}

impl Span {
    /// What this kind of span carries besides its time, request, slot and mode. The flight record
    /// and the exported traces use these names. What was not there has no field: a graph that was captured, a client
    /// that was waited for, a place that tokens were restored from, cached tokens that were read again.
    pub fn fields(&self) -> SmallVec<[(&'static str, Field); 11]> {
        use Field::{Int, Name};
        let a = self.args;
        let mut f = SmallVec::new();
        match self.kind {
            SpanKind::QueueWait => f.push(("prompt_tokens", Int(a[0]))),
            SpanKind::Restore => {
                let note = RestoreNote::unpack(a[3]);
                f.extend([("cached_tokens", Int(a[0])), ("shared_prefix", Int(a[1])), ("prompt_tokens", Int(a[2])), ("cache", Name(note.cache.name()))]);
                if note.from != RestoreSource::Nothing {
                    f.push(("from", Name(note.from.name())));
                }
                if let Some(l) = note.loss {
                    f.extend([("loss", Name(l.reason.name())), ("loss_at", Int(l.at)), ("loss_tokens", Int(l.tokens))]);
                }
            }
            SpanKind::PrefillChunk => f.extend([("start", Int(a[0])), ("rows", Int(a[1])), ("index", Int(a[2]))]),
            SpanKind::FirstToken => {
                f.push(("position", Int(a[0])));
                f.extend(on_the_way(StepNote::unpack(a[3])));
            }
            SpanKind::DecodeStep => {
                let (w, note) = (StepShapeWord::unpack(a[1]), StepNote::unpack(a[3]));
                f.extend([
                    ("position", Int(a[0])),
                    ("batch", Int(w.batch as u64)),
                    ("graph_batch", Int(w.graph_batch as u64)),
                    ("k", Int(w.k as u64)),
                    ("rows", Int(w.rows as u64)),
                    ("n_emit", Int(w.n_emit as u64)),
                    ("n_acc", Int(w.n_acc as u64)),
                    ("candidates", Int(a[2])),
                    ("source", Name(note.source.name())),
                ]);
                f.extend(on_the_way(note));
            }
            SpanKind::BatchStep => f.extend([("batch", Int(a[0])), ("graph_batch", Int(a[1])), ("k", Int(a[2]))]),
            SpanKind::TraceParent => {}
            SpanKind::Submitted => {
                let flag = |bit| Int((a[3] & bit != 0) as u64);
                f.extend([
                    ("prompt_tokens", Int(a[0])),
                    ("max_new_tokens", Int(a[1])),
                    ("k", Int(a[2])),
                    ("stream", flag(SUBMITTED_STREAM)),
                    ("constrained", flag(SUBMITTED_CONSTRAINED)),
                    ("logprobs", flag(SUBMITTED_LOGPROBS)),
                    ("ignore_eos", flag(SUBMITTED_IGNORE_EOS)),
                ]);
            }
            SpanKind::Finished => f.extend([
                ("finish", Name(Ending::from_code(a[0]).name())),
                ("completion_tokens", Int(a[1])),
                ("cached_tokens", Int(a[2])),
                ("kv_bytes", Int(a[3])),
            ]),
        }
        f
    }

    /// The context a [`SpanKind::TraceParent`] record carries.
    pub fn trace_context(&self) -> Option<TraceContext> {
        let [high, low, span_id, sampled] = self.args;
        (self.kind == SpanKind::TraceParent).then_some(TraceContext { trace_id: (high as u128) << 64 | low as u128, span_id, sampled: sampled != 0 })
    }
}

/// What became of the spans a trace exporter took. On `/metrics` with or without an exporter, so
/// that the first loss is an increase from 0.
#[derive(Debug, Default)]
pub struct TraceExport {
    accepted: AtomicU64,
    rejected: AtomicU64,
    dropped: AtomicU64,
    failures: AtomicU64,
}

impl TraceExport {
    /// Spans the collector took.
    pub fn accept(&self, spans: u64) {
        self.accepted.fetch_add(spans, Relaxed);
    }
    /// Spans the collector refused for good.
    pub fn reject(&self, spans: u64) {
        self.rejected.fetch_add(spans, Relaxed);
    }
    /// Spans given up here: the ring or the queue ran over, or the collector stayed away too long.
    pub fn drop_spans(&self, spans: u64) {
        self.dropped.fetch_add(spans, Relaxed);
    }
    /// An attempt that brought no answer, or one that asks to come back later.
    pub fn fail(&self) {
        self.failures.fetch_add(1, Relaxed);
    }

    pub fn accepted(&self) -> u64 {
        self.accepted.load(Relaxed)
    }
    pub fn rejected(&self) -> u64 {
        self.rejected.load(Relaxed)
    }
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Relaxed)
    }
    pub fn failures(&self) -> u64 {
        self.failures.load(Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    fn parse(v: &str) -> Option<TraceContext> {
        TraceContext::parse(v.as_bytes())
    }

    #[test]
    fn the_recommendations_example_is_read() {
        let c = parse(EXAMPLE).unwrap();
        assert_eq!((c.trace_id, c.span_id, c.sampled), (0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736, 0x00f0_67aa_0ba9_02b7, true));
        assert!(!parse(&EXAMPLE.replace("-01", "-00")).unwrap().sampled);
        // Bit 0 is the sampled flag; the others mean nothing yet.
        assert!(!parse(&EXAMPLE.replace("-01", "-fe")).unwrap().sampled);
        assert!(parse(&EXAMPLE.replace("-01", "-ff")).unwrap().sampled);
    }

    #[test]
    fn values_the_recommendation_says_to_ignore_are_ignored() {
        let zero_trace = EXAMPLE.replace("4bf92f3577b34da6a3ce929d0e0e4736", &"0".repeat(32));
        let zero_span = EXAMPLE.replace("00f067aa0ba902b7", &"0".repeat(16));
        let upper = EXAMPLE.to_uppercase();
        let (longer, dashed, shorter) = (format!("{EXAMPLE}0"), format!("{EXAMPLE}-more"), &EXAMPLE[..54]);
        let (forbidden, moved, not_hex) = (EXAMPLE.replacen("00", "ff", 1), EXAMPLE.replacen("-4", "4-", 1), EXAMPLE.replace("-01", "-0g"));
        for v in ["", "00", "00-", &zero_trace, &zero_span, &upper, &longer, &dashed, shorter, &forbidden, &moved, &not_hex, &format!(" {EXAMPLE}")] {
            assert_eq!(parse(v), None, "{v:?}");
        }
        assert_eq!(TraceContext::parse(&[0xff; 55]), None);
    }

    #[test]
    fn a_later_version_is_read_by_its_first_four_fields() {
        let want = parse(EXAMPLE);
        for v in [EXAMPLE.replacen("00", "01", 1), format!("{}-what-the-future-will-be-like", EXAMPLE.replacen("00", "cc", 1))] {
            assert_eq!(parse(&v), want, "{v}");
        }
        assert_eq!(parse(&format!("{}.more", EXAMPLE.replacen("00", "cc", 1))), None, "the flags end at the string's end or a dash");
    }

    #[test]
    fn two_headers_name_no_caller() {
        let from = |v: &[&str]| TraceContext::from_headers(v.iter().map(|v| v.as_bytes()));
        assert_eq!(from(&[EXAMPLE]), parse(EXAMPLE));
        assert_eq!(from(&[]), None);
        assert_eq!(from(&["nonsense"]), None);
        assert_eq!(from(&[EXAMPLE, EXAMPLE]), None);
    }

    /// Who reads the fields sees what a step had to wait for only where it did.
    #[test]
    fn a_note_adds_fields_only_where_it_says_something() {
        use crate::telemetry::{CacheOutcome, DraftSource, LossNote, LossReason};
        let fields = |kind, last: u64| Span { kind, mode: 0, slot: 0, request: 7, start_us: 1, dur_us: 0, args: [0, 0, 0, last] }.fields();
        let plain = fields(SpanKind::DecodeStep, DraftSource::Mtp as u64);
        assert_eq!((plain.len(), plain[8]), (9, ("source", Field::Name("mtp"))));
        let noted = fields(SpanKind::DecodeStep, StepNote { source: DraftSource::Mtp, waited: true, graph_us: 40 }.pack());
        assert_eq!((&noted[..9], &noted[9..]), (&plain[..], &[("graph_us", Field::Int(40)), ("client_waited", Field::Int(1))][..]));
        assert_eq!(fields(SpanKind::FirstToken, 0).len(), 1);
        let restore = |from| fields(SpanKind::Restore, RestoreNote { cache: CacheOutcome::Repeat, from, loss: None }.pack());
        assert_eq!(restore(RestoreSource::Nothing).last(), Some(&("cache", Field::Name("repeat"))));
        assert_eq!(restore(RestoreSource::Ssd).last(), Some(&("from", Field::Name("ssd"))));
        let loss = Some(LossNote { reason: LossReason::EvictedRam, at: 640, tokens: 200 });
        let lost = fields(SpanKind::Restore, RestoreNote { loss, ..Default::default() }.pack());
        assert_eq!(lost[4..], [("loss", Field::Name("evicted_ram")), ("loss_at", Field::Int(640)), ("loss_tokens", Field::Int(200))]);
    }

    #[test]
    fn a_context_survives_the_ring() {
        let c = parse(EXAMPLE).unwrap();
        let span = |kind| Span { kind, mode: 0, slot: 0, request: 7, start_us: 1, dur_us: 0, args: c.to_args() };
        assert_eq!(span(SpanKind::TraceParent).trace_context(), Some(c));
        assert_eq!(span(SpanKind::DecodeStep).trace_context(), None);
    }
}

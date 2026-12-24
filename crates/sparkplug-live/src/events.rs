//! Spans to events. The only file that knows `SpanKind`, how a span packs its arguments, and which kinds are new.
use sparkplug_core::telemetry::{CacheOutcome, DraftSource, Ending, LossNote, Mode, RestoreNote, Span, SpanKind, StepNote, StepShapeWord};
/// Flags of a request, as its first span carries them.
pub(crate) use sparkplug_core::telemetry::{
    SUBMITTED_CONSTRAINED as CONSTRAINED, SUBMITTED_IGNORE_EOS as IGNORE_EOS, SUBMITTED_LOGPROBS as LOGPROBS, SUBMITTED_STREAM as STREAM,
};

use crate::rates::SECOND;
use crate::schema::SpanRow;

/// One thing the engine recorded. Times are microseconds since the epoch of its telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Event {
    pub request: u64,
    pub slot: u32,
    pub mode: Mode,
    pub start: u64,
    pub end: u64,
    pub what: What,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum What {
    /// A request has come in. `flags`: [`STREAM`] and its neighbours.
    Submitted { prompt: u32, max_new: u32, k: u32, flags: u64 },
    /// It has left the queue, where it was from `start` to `end`.
    Admitted { prompt: u32 },
    /// It has a slot, whose first `cached` positions are its prompt's.
    Restored { cached: u32, prompt: u32, cache: CacheOutcome, loss: Option<LossNote> },
    /// One pass over its prompt, up to `reached`.
    Prefilled { reached: u32, rows: u32 },
    /// Its first token; the slot holds `positions` after it.
    First { positions: u32 },
    /// One step of its stream.
    Step(Step),
    /// One round of steps over all streams.
    Tick,
    /// It is over, whether it ran or not. `start` is when it came.
    Finished { finish: &'static str, tokens: u32, cached: u32, kv_bytes: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Step {
    /// Positions the slot held before it.
    pub position: u32,
    /// Streams that decoded in the same round.
    pub streams: u32,
    /// Rows of the program's window: one, and one for every draft that any of its streams had.
    pub rows: u32,
    /// Drafts of this stream, and those of them that were right. An engine that does not name who drafted counts none of either.
    pub drafted: u32,
    pub accepted: u32,
    pub emitted: u32,
    pub source: DraftSource,
    /// It captured its graph, which the steps after it replay.
    pub graph: bool,
}

/// What a span says; `None` for a kind that says nothing here.
pub(crate) fn event(s: &Span) -> Option<Event> {
    let a = s.args;
    let small = |v: u64| v.min(u32::MAX as u64) as u32;
    let what = match s.kind {
        SpanKind::QueueWait => What::Admitted { prompt: small(a[0]) },
        SpanKind::Restore => {
            let RestoreNote { cache, loss, .. } = RestoreNote::unpack(a[3]);
            What::Restored { cached: small(a[0]), prompt: small(a[2]), cache, loss }
        }
        SpanKind::PrefillChunk => What::Prefilled { reached: small(a[0].saturating_add(a[1])), rows: small(a[1]) },
        SpanKind::FirstToken => What::First { positions: small(a[0].saturating_add(1)) },
        SpanKind::DecodeStep => {
            let (w, note) = (StepShapeWord::unpack(a[1]), StepNote::unpack(a[3]));
            What::Step(Step {
                position: small(a[0]),
                streams: w.batch as u32,
                rows: w.rows as u32,
                drafted: w.k as u32,
                // A window that the host or a constraint wrote may be of K = 0 and still say how many of its drafts were kept.
                accepted: w.n_acc.min(w.k) as u32,
                emitted: w.n_emit as u32,
                source: note.source,
                graph: note.graph_us > 0,
            })
        }
        SpanKind::BatchStep => What::Tick,
        SpanKind::Submitted => What::Submitted { prompt: small(a[0]), max_new: small(a[1]), k: small(a[2]), flags: a[3] },
        SpanKind::Finished => What::Finished { finish: Ending::from_code(a[0]).name(), tokens: small(a[1]), cached: small(a[2]), kv_bytes: a[3] },
        SpanKind::TraceParent => return None,
    };
    Some(Event { request: s.request, slot: s.slot, mode: Mode::from_code(s.mode), start: s.start_us, end: s.start_us.saturating_add(s.dur_us), what })
}

/// The passes and steps of one request, the last 512, for a page about it that knows when it came.
pub(crate) fn rows(spans: &[Span], request: u64, epoch_unix_us: u64, submitted_unix_ms: u64) -> Vec<SpanRow> {
    let row = |s: &Span| {
        let (rows, tokens, streams) = match event(s).map(|e| e.what) {
            Some(What::Prefilled { rows, .. }) => (rows, 0, 0),
            Some(What::First { .. }) => (0, 1, 0),
            Some(What::Step(s)) => (s.rows, s.emitted, s.streams),
            Some(What::Finished { tokens, .. }) => (0, tokens, 0),
            _ => (0, 0, 0),
        };
        let at_ms = epoch_unix_us.saturating_add(s.start_us) as f64 / 1000.0 - submitted_unix_ms as f64;
        SpanRow { kind: s.kind.name().into(), at_ms: at_ms.max(0.0), ms: s.dur_us as f64 / 1000.0, rows, tokens, streams }
    };
    let mut out: Vec<SpanRow> = spans.iter().rev().filter(|s| s.request == request && s.kind != SpanKind::BatchStep).take(512).map(row).collect();
    out.reverse();
    out
}

/// Spans may lie ahead of the clock, but not by more than the longest time that a rate is taken over.
const AHEAD: u64 = 60 * SECOND;

impl Event {
    /// The same as it was read at `now`. One that ends too far ahead has no true end and is taken to end now: otherwise all that goes
    /// by the end of the last one would stand still for good.
    pub fn read_at(self, now: u64) -> Event {
        if self.end <= now.saturating_add(AHEAD) {
            return self;
        }
        Event { start: self.start.min(now), end: now, ..self }
    }

    /// Whether the engine's own thread wrote it. The first span of a request comes from the thread that submits it, and so may the
    /// last one of a request that never ran.
    pub fn of_the_engine(&self) -> bool {
        !matches!(self.what, What::Submitted { .. } | What::Finished { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(kind: SpanKind, args: [u64; 4]) -> Span {
        Span { kind, mode: 1, slot: 3, request: 9, start_us: 100, dur_us: 25, args }
    }

    #[test]
    fn every_kind_of_span_says_what_its_arguments_mean() {
        let of = |kind, args| event(&span(kind, args)).unwrap().what;
        assert_eq!(of(SpanKind::QueueWait, [900, 0, 0, 0]), What::Admitted { prompt: 900 });
        assert_eq!(of(SpanKind::Restore, [640, 700, 900, 2]), What::Restored { cached: 640, prompt: 900, cache: CacheOutcome::Continuation, loss: None });
        assert_eq!(of(SpanKind::PrefillChunk, [640, 259, 0, 0]), What::Prefilled { reached: 899, rows: 259 });
        assert_eq!(of(SpanKind::FirstToken, [899, 0, 0, 0]), What::First { positions: 900 });
        let word = StepShapeWord { batch: 8, graph_batch: 4, k: 2, rows: 3, n_emit: 2, n_acc: 1 }.pack();
        let step = Step { position: 1000, streams: 8, rows: 3, drafted: 2, accepted: 1, emitted: 2, source: DraftSource::Lookup, graph: false };
        assert_eq!(of(SpanKind::DecodeStep, [1000, word, 40, 2]), What::Step(step));
        let captured = StepNote { source: DraftSource::Lookup, graph_us: 90_000, ..Default::default() }.pack();
        assert_eq!(of(SpanKind::DecodeStep, [1000, word, 40, captured]), What::Step(Step { graph: true, ..step }));
        assert_eq!(of(SpanKind::BatchStep, [8, 4, 2, 0]), What::Tick);
        assert_eq!(of(SpanKind::Submitted, [900, 256, 2, STREAM | IGNORE_EOS]), What::Submitted { prompt: 900, max_new: 256, k: 2, flags: 9 });
        for ending in Ending::ALL {
            let finish = ending.name();
            assert_eq!(of(SpanKind::Finished, [ending as u64, 40, 640, 5_940]), What::Finished { finish, tokens: 40, cached: 640, kv_bytes: 5_940 });
        }
        assert_eq!(event(&span(SpanKind::TraceParent, [1, 2, 3, 1])), None);
        let e = event(&span(SpanKind::BatchStep, [0; 4])).unwrap();
        assert_eq!((e.request, e.slot, e.mode, e.start, e.end), (9, 3, Mode::Speculative, 100, 125));
    }

    /// More right than there were would be an acceptance above one.
    #[test]
    fn drafts_that_nobody_is_named_for_do_not_count() {
        let word = StepShapeWord { batch: 1, graph_batch: 1, k: 0, rows: 5, n_emit: 5, n_acc: 4 }.pack();
        let step = Step { position: 70, streams: 1, rows: 5, drafted: 0, accepted: 0, emitted: 5, source: DraftSource::None, graph: false };
        assert_eq!(event(&span(SpanKind::DecodeStep, [70, word, 0, 0])).unwrap().what, What::Step(step));
    }

    #[test]
    fn arguments_beyond_their_range_do_not_wrap() {
        let of = |kind, args| event(&span(kind, args)).unwrap().what;
        assert_eq!(of(SpanKind::QueueWait, [u64::MAX, 0, 0, 0]), What::Admitted { prompt: u32::MAX });
        assert_eq!(of(SpanKind::PrefillChunk, [u64::MAX, 8, 0, 0]), What::Prefilled { reached: u32::MAX, rows: 8 });
        assert_eq!(of(SpanKind::Restore, [0, 0, 1, 77]), What::Restored { cached: 0, prompt: 1, cache: CacheOutcome::Miss, loss: None });
        assert_eq!(of(SpanKind::FirstToken, [u64::MAX, 0, 0, 0]), What::First { positions: u32::MAX });
        let unknown = What::Finished { finish: "failed", tokens: u32::MAX, cached: 0, kv_bytes: u64::MAX };
        assert_eq!(of(SpanKind::Finished, [u64::MAX, u64::MAX, 0, u64::MAX]), unknown);
        let word = StepShapeWord { n_acc: 9, ..StepShapeWord::unpack(u64::MAX) }.pack();
        let step = Step { position: u32::MAX, streams: 255, rows: 255, drafted: 255, accepted: 9, emitted: 255, source: DraftSource::None, graph: true };
        assert_eq!(of(SpanKind::DecodeStep, [u64::MAX, word, 0, u64::MAX]), What::Step(step));
    }

    /// A span may lie ahead, but not in another century.
    #[test]
    fn times_beyond_their_range_do_not_wrap_and_none_is_far_ahead() {
        let first = span(SpanKind::FirstToken, [8, 0, 0, 0]);
        let (late, long) = (Span { start_us: u64::MAX - 5, ..first }, Span { dur_us: u64::MAX, ..first });
        let times = |s: &Span, now| event(s).map(|e| e.read_at(now)).map(|e| (e.start, e.end)).unwrap();
        assert_eq!([&first, &late, &long].map(|s| times(s, 700)), [(100, 125), (700, 700), (100, 700)]);
        assert_eq!([&late, &long].map(|s| times(s, u64::MAX)), [(u64::MAX - 5, u64::MAX), (100, u64::MAX)]);
        let ahead = |by: u64| Span { start_us: 700 + by - 25, ..first };
        assert_eq!([25, AHEAD, AHEAD + 1].map(|by| times(&ahead(by), 700)), [(700, 725), (675 + AHEAD, 700 + AHEAD), (700, 700)]);
        let at = rows(&[first, late, long], 9, 7_900, 7).iter().map(|r| r.at_ms).collect::<Vec<_>>();
        assert_eq!(at, [1.0, u64::MAX as f64 / 1000.0 - 7.0, 1.0]);
    }
}

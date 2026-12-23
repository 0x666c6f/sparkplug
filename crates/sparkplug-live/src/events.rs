//! Spans to events. The only file that knows `SpanKind`, how a span packs its arguments, and which kinds are new.
use sparkplug_core::telemetry::{CacheOutcome, DraftSource, Mode, Span, SpanKind, StepShapeWord};

use crate::schema::SpanRow;

/// Flags of a request, as its first span carries them.
pub(crate) const STREAM: u64 = 1;
pub(crate) const CONSTRAINED: u64 = 2;
pub(crate) const LOGPROBS: u64 = 4;
pub(crate) const IGNORE_EOS: u64 = 8;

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
    Restored { cached: u32, prompt: u32, cache: CacheOutcome },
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
}

/// How a request ended, by the code of its last span.
const ENDINGS: [&str; 5] = ["stop", "length", "cancelled", "failed", "rejected"];

/// What a span says; `None` for a kind that says nothing here, or that this version does not know.
///
/// The codes 7 and 8 are compared as numbers: an engine that does not write them yet has no names for them.
pub(crate) fn event(s: &Span) -> Option<Event> {
    let a = s.args;
    let small = |v: u64| v.min(u32::MAX as u64) as u32;
    let what = match s.kind as u8 {
        0 => What::Admitted { prompt: small(a[0]) },
        1 => What::Restored { cached: small(a[0]), prompt: small(a[2]), cache: CacheOutcome::ALL.get(a[3] as usize).copied().unwrap_or_default() },
        2 => What::Prefilled { reached: small(a[0].saturating_add(a[1])), rows: small(a[1]) },
        3 => What::First { positions: small(a[0].saturating_add(1)) },
        4 => {
            let w = StepShapeWord::unpack(a[1]);
            What::Step(Step {
                position: small(a[0]),
                streams: w.batch as u32,
                rows: w.rows as u32,
                drafted: w.k as u32,
                // A window that the host or a constraint wrote may be of K = 0 and still say how many of its drafts were kept.
                accepted: w.n_acc.min(w.k) as u32,
                emitted: w.n_emit as u32,
                source: DraftSource::ALL.get(a[3] as usize).copied().unwrap_or_default(),
            })
        }
        5 => What::Tick,
        7 => What::Submitted { prompt: small(a[0]), max_new: small(a[1]), k: small(a[2]), flags: a[3] },
        8 => What::Finished { finish: ENDINGS.get(a[0] as usize).copied().unwrap_or("failed"), tokens: small(a[1]), cached: small(a[2]), kv_bytes: a[3] },
        _ => return None,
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
        let at_ms = (epoch_unix_us + s.start_us) as f64 / 1000.0 - submitted_unix_ms as f64;
        SpanRow { kind: s.kind.name().into(), at_ms: at_ms.max(0.0), ms: s.dur_us as f64 / 1000.0, rows, tokens, streams }
    };
    let mut out: Vec<SpanRow> = spans.iter().rev().filter(|s| s.request == request && s.kind != SpanKind::BatchStep).take(512).map(row).collect();
    out.reverse();
    out
}

impl Event {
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
        assert_eq!(of(SpanKind::Restore, [640, 700, 900, 2]), What::Restored { cached: 640, prompt: 900, cache: CacheOutcome::Continuation });
        assert_eq!(of(SpanKind::PrefillChunk, [640, 259, 0, 0]), What::Prefilled { reached: 899, rows: 259 });
        assert_eq!(of(SpanKind::FirstToken, [899, 0, 0, 0]), What::First { positions: 900 });
        let word = StepShapeWord { batch: 8, graph_batch: 4, k: 2, rows: 3, n_emit: 2, n_acc: 1 }.pack();
        let step = Step { position: 1000, streams: 8, rows: 3, drafted: 2, accepted: 1, emitted: 2, source: DraftSource::Lookup };
        assert_eq!(of(SpanKind::DecodeStep, [1000, word, 40, 2]), What::Step(step));
        assert_eq!(of(SpanKind::BatchStep, [8, 4, 2, 0]), What::Tick);
        assert_eq!(event(&span(SpanKind::TraceParent, [1, 2, 3, 1])), None);
        let e = event(&span(SpanKind::BatchStep, [0; 4])).unwrap();
        assert_eq!((e.request, e.slot, e.mode, e.start, e.end), (9, 3, Mode::Speculative, 100, 125));
    }

    /// More right than there were would be an acceptance above one.
    #[test]
    fn drafts_that_nobody_is_named_for_do_not_count() {
        let word = StepShapeWord { batch: 1, graph_batch: 1, k: 0, rows: 5, n_emit: 5, n_acc: 4 }.pack();
        let step = Step { position: 70, streams: 1, rows: 5, drafted: 0, accepted: 0, emitted: 5, source: DraftSource::None };
        assert_eq!(event(&span(SpanKind::DecodeStep, [70, word, 0, 0])).unwrap().what, What::Step(step));
    }

    #[test]
    fn arguments_beyond_their_range_do_not_wrap() {
        let of = |kind, args| event(&span(kind, args)).unwrap().what;
        assert_eq!(of(SpanKind::QueueWait, [u64::MAX, 0, 0, 0]), What::Admitted { prompt: u32::MAX });
        assert_eq!(of(SpanKind::PrefillChunk, [u64::MAX, 8, 0, 0]), What::Prefilled { reached: u32::MAX, rows: 8 });
        assert_eq!(of(SpanKind::Restore, [0, 0, 1, 77]), What::Restored { cached: 0, prompt: 1, cache: CacheOutcome::Miss });
    }
}

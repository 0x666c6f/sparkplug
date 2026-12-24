//! The flight-recorder ring: a bounded, overwrite-oldest ring of fixed-size span records with a
//! per-entry sequence lock. Producers never block or allocate; a reader that falls more than one
//! ring behind counts the records it lost (ADR-007).
use std::sync::atomic::{fence, AtomicU64, Ordering};

use super::{CacheOutcome, DraftSource, LossReason};

/// What a span measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SpanKind {
    /// `args`: prompt tokens.
    QueueWait = 0,
    /// Prefix-cache lookup and restore (`StatePool::acquire`). `args`: cached tokens, shared prefix,
    /// prompt tokens, [`RestoreNote`].
    Restore = 1,
    /// One eager prefill pass, or a turn of the image encoder for the prompt, which has 0 rows. `args`: start position, rows, pass index.
    PrefillChunk = 2,
    /// Last prompt row's head + first sample. `args`: position, packed shape and [`StepNote`] as in a decode step.
    FirstToken = 3,
    /// One decode step of one slot. `args`: position, packed shape (see [`StepShapeWord`]),
    /// head candidates, [`StepNote`].
    DecodeStep = 4,
    /// The decode steps of one engine tick, over every decoding slot. `args`: batch size, graph batch, K.
    BatchStep = 5,
    /// The caller's trace context of a request: a note, not a span of time. `args`: trace id (high
    /// and low half), span id, 1 when the caller samples.
    TraceParent = 6,
    /// A request has come in: a note as well, before any span of the request's work. `args`: prompt tokens,
    /// `max_new_tokens`, K, flags ([`SUBMITTED_STREAM`] and its neighbours).
    Submitted = 7,
    /// A request is over, whether it ran or not: from submit to end, and the last span it has. `args`:
    /// `Ending` code, completion tokens, cached tokens, KV bytes held.
    Finished = 8,
}

/// Flags of a [`SpanKind::Submitted`]: the client reads the answer while it is written.
pub const SUBMITTED_STREAM: u64 = 1;
/// The request has a constraint on its output.
pub const SUBMITTED_CONSTRAINED: u64 = 2;
/// It asks for logprobs.
pub const SUBMITTED_LOGPROBS: u64 = 4;
/// It does not stop at the architecture's EOS.
pub const SUBMITTED_IGNORE_EOS: u64 = 8;

impl SpanKind {
    pub fn name(self) -> &'static str {
        match self {
            SpanKind::QueueWait => "queue_wait",
            SpanKind::Restore => "restore",
            SpanKind::PrefillChunk => "prefill_chunk",
            SpanKind::FirstToken => "first_token",
            SpanKind::DecodeStep => "decode_step",
            SpanKind::BatchStep => "batch_step",
            SpanKind::TraceParent => "trace_parent",
            SpanKind::Submitted => "submitted",
            SpanKind::Finished => "finished",
        }
    }
    fn from_code(c: u8) -> Option<SpanKind> {
        use SpanKind::*;
        [QueueWait, Restore, PrefillChunk, FirstToken, DecodeStep, BatchStep, TraceParent, Submitted, Finished].get(c as usize).copied()
    }
}

/// One record: 64 bytes of payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub kind: SpanKind,
    /// Mode code (`Mode as u8`) of the request or step.
    pub mode: u8,
    pub slot: u32,
    pub request: u64,
    /// Microseconds since the telemetry epoch.
    pub start_us: u64,
    pub dur_us: u64,
    pub args: [u64; 4],
}

/// The decode-step shape packed into one word: batch size, graph batch, K, rows, emitted and
/// accepted tokens (8 bits each).
///
/// `k` counts the drafts that the request's window verified, whoever made them ([`DraftSource`](super::DraftSource),
/// beside it in the span), and `n_acc` those of them that were accepted. `rows` is the longest window of the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepShapeWord {
    pub batch: u8,
    pub graph_batch: u8,
    pub k: u8,
    pub rows: u8,
    pub n_emit: u8,
    pub n_acc: u8,
}

impl StepShapeWord {
    pub fn pack(self) -> u64 {
        u64::from_le_bytes([self.batch, self.graph_batch, self.k, self.rows, self.n_emit, self.n_acc, 0, 0])
    }
    pub fn unpack(w: u64) -> StepShapeWord {
        let b = w.to_le_bytes();
        StepShapeWord { batch: b[0], graph_batch: b[1], k: b[2], rows: b[3], n_emit: b[4], n_acc: b[5] }
    }
}

/// Where a request's cached tokens came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum RestoreSource {
    /// Nowhere: nothing was restored.
    #[default]
    Nothing = 0,
    /// A slot of the pool, in place or copied.
    Slot = 1,
    /// The RAM tier.
    Ram = 2,
    /// The SSD prefix cache.
    Ssd = 3,
}

impl RestoreSource {
    pub const ALL: [RestoreSource; 4] = [RestoreSource::Nothing, RestoreSource::Slot, RestoreSource::Ram, RestoreSource::Ssd];

    pub fn name(self) -> &'static str {
        match self {
            RestoreSource::Nothing => "nothing",
            RestoreSource::Slot => "slot",
            RestoreSource::Ram => "ram",
            RestoreSource::Ssd => "ssd",
        }
    }
}

/// The last word of a [`SpanKind::Restore`]: the outcome in the first byte, as it always was, and where the tokens
/// came from in the second. What was lost has the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RestoreNote {
    pub cache: CacheOutcome,
    pub from: RestoreSource,
    /// What the request lost: tokens that the prefix cache has or had, and that it read all the same.
    pub loss: Option<LossNote>,
}

/// The reason that cost a request the most tokens, how many, and the first position that no cached text had
/// ([`super::CacheLoss`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LossNote {
    pub reason: LossReason,
    pub at: u64,
    pub tokens: u64,
}

/// Bits for a number of tokens in the word: four million of them, and a larger number counts as that.
const TOKENS: u32 = 22;

impl RestoreNote {
    pub fn pack(self) -> u64 {
        let most = (1 << TOKENS) - 1;
        let loss = self.loss.map_or(0, |l| (l.reason as u64 + 1) << 16 | l.at.min(most) << 20 | l.tokens.min(most) << (20 + TOKENS));
        self.cache as u64 | (self.from as u64) << 8 | loss
    }
    pub fn unpack(w: u64) -> RestoreNote {
        let [cache, from, ..] = w.to_le_bytes();
        let reason = (w >> 16 & 0xf).checked_sub(1).and_then(|r| LossReason::ALL.get(r as usize).copied());
        RestoreNote {
            cache: CacheOutcome::from_code(cache as u64),
            from: RestoreSource::ALL.get(from as usize).copied().unwrap_or_default(),
            loss: reason.map(|reason| LossNote { reason, at: w >> 20 & ((1 << TOKENS) - 1), tokens: w >> (20 + TOKENS) }),
        }
    }
}

/// The last word of a step's span: who drafted in the first byte, as it always was, and what else happened on the way
/// to it that no other span says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepNote {
    pub source: DraftSource,
    /// The stream was left out of a round since its last token, because its client had not read what was there.
    pub waited: bool,
    /// The part of the step's time in which its program was captured as a graph.
    pub graph_us: u64,
}

impl StepNote {
    pub fn pack(self) -> u64 {
        self.source as u64 | (self.waited as u64) << 8 | self.graph_us.min(u64::MAX >> 16) << 16
    }
    pub fn unpack(w: u64) -> StepNote {
        StepNote { source: DraftSource::from_code(w & 0xff), waited: w >> 8 & 1 != 0, graph_us: w >> 16 }
    }
}

impl From<DraftSource> for StepNote {
    fn from(source: DraftSource) -> StepNote {
        StepNote { source, ..Default::default() }
    }
}

struct Entry {
    seq: AtomicU64,
    w: [AtomicU64; 8],
}

/// The ring. Capacity is a power of two.
pub struct SpanRing {
    entries: Box<[Entry]>,
    mask: u64,
    head: AtomicU64,
}

impl std::fmt::Debug for SpanRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpanRing").field("capacity", &self.entries.len()).field("written", &self.written()).finish()
    }
}

impl SpanRing {
    pub fn new(capacity: usize) -> SpanRing {
        let cap = capacity.max(2).next_power_of_two();
        let entries = (0..cap).map(|_| Entry { seq: AtomicU64::new(0), w: Default::default() }).collect();
        SpanRing { entries, mask: cap as u64 - 1, head: AtomicU64::new(0) }
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Records ever pushed.
    pub fn written(&self) -> u64 {
        self.head.load(Ordering::Acquire)
    }

    /// Wait-free: one `fetch_add` and ten stores.
    pub fn push(&self, s: &Span) {
        let i = self.head.fetch_add(1, Ordering::AcqRel);
        let e = &self.entries[(i & self.mask) as usize];
        e.seq.store(2 * i + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        let words = [s.kind as u64 | (s.mode as u64) << 8 | (s.slot as u64) << 32, s.request, s.start_us, s.dur_us, s.args[0], s.args[1], s.args[2], s.args[3]];
        for (slot, w) in e.w.iter().zip(words) {
            slot.store(w, Ordering::Relaxed);
        }
        e.seq.store(2 * i + 2, Ordering::Release);
    }

    /// Appends the records from `*cursor` on to `out` and advances the cursor. Stops at a record
    /// still being written. Returns how many records were lost to overwriting.
    pub fn read_from(&self, cursor: &mut u64, out: &mut Vec<Span>) -> u64 {
        let head = self.head.load(Ordering::Acquire);
        let cap = self.entries.len() as u64;
        let mut lost = 0;
        if head.saturating_sub(*cursor) > cap {
            lost += head - cap - *cursor;
            *cursor = head - cap;
        }
        while *cursor < head {
            let i = *cursor;
            let e = &self.entries[(i & self.mask) as usize];
            let s1 = e.seq.load(Ordering::Acquire);
            if s1 < 2 * i + 2 {
                break; // not yet complete
            }
            if s1 > 2 * i + 2 {
                lost += 1; // overwritten by a later lap
                *cursor += 1;
                continue;
            }
            let w: [u64; 8] = std::array::from_fn(|k| e.w[k].load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if e.seq.load(Ordering::Relaxed) != s1 {
                lost += 1;
                *cursor += 1;
                continue;
            }
            if let Some(kind) = SpanKind::from_code(w[0] as u8) {
                out.push(Span {
                    kind,
                    mode: (w[0] >> 8) as u8,
                    slot: (w[0] >> 32) as u32,
                    request: w[1],
                    start_us: w[2],
                    dur_us: w[3],
                    args: [w[4], w[5], w[6], w[7]],
                });
            }
            *cursor += 1;
        }
        lost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn span(i: u64) -> Span {
        Span { kind: SpanKind::DecodeStep, mode: 0, slot: (i % 3) as u32, request: i, start_us: 10 * i, dur_us: i + 1, args: [i, 2 * i, 3 * i, 4 * i] }
    }

    #[test]
    fn records_round_trip_in_order() {
        let r = SpanRing::new(8);
        for i in 0..5 {
            r.push(&span(i));
        }
        let (mut cur, mut out) = (0, vec![]);
        assert_eq!(r.read_from(&mut cur, &mut out), 0);
        assert_eq!(out, (0..5).map(span).collect::<Vec<_>>());
        assert_eq!(cur, 5);
        assert_eq!(r.read_from(&mut cur, &mut out), 0);
        assert_eq!(out.len(), 5, "nothing new");
    }

    #[test]
    fn every_kind_survives_the_ring() {
        let r = SpanRing::new(16);
        let kinds: Vec<SpanKind> = (0..=u8::MAX).filter_map(SpanKind::from_code).collect();
        kinds.iter().for_each(|&kind| r.push(&Span { kind, ..span(1) }));
        let mut out = vec![];
        r.read_from(&mut 0, &mut out);
        assert_eq!(out.iter().map(|s| s.kind).collect::<Vec<_>>(), kinds);
        assert_eq!(kinds.iter().map(|&k| k as usize).collect::<Vec<_>>(), (0..kinds.len()).collect::<Vec<_>>(), "a kind is its code");
        assert_eq!((kinds.len(), kinds[7].name(), kinds[8].name()), (9, "submitted", "finished"));
    }

    #[test]
    fn a_slow_reader_loses_the_oldest_records_and_counts_them() {
        let r = SpanRing::new(4);
        for i in 0..10 {
            r.push(&span(i));
        }
        let (mut cur, mut out) = (0, vec![]);
        assert_eq!(r.read_from(&mut cur, &mut out), 6);
        assert_eq!(out.iter().map(|s| s.request).collect::<Vec<_>>(), vec![6, 7, 8, 9]);
    }

    #[test]
    fn concurrent_producers_never_corrupt_a_record() {
        let r = Arc::new(SpanRing::new(1 << 12));
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let r = r.clone();
                std::thread::spawn(move || {
                    for i in 0..500u64 {
                        r.push(&span(t * 1_000 + i));
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        let (mut cur, mut out) = (0, vec![]);
        assert_eq!(r.read_from(&mut cur, &mut out), 0);
        assert_eq!(out.len(), 2_000);
        for s in &out {
            assert_eq!(*s, span(s.request), "torn record");
        }
    }

    #[test]
    fn shape_word_packs_six_fields() {
        let w = StepShapeWord { batch: 3, graph_batch: 4, k: 0, rows: 1, n_emit: 1, n_acc: 0 };
        assert_eq!(StepShapeWord::unpack(w.pack()), w);
    }

    #[test]
    fn the_last_words_come_back_and_begin_with_the_code_that_was_there_alone() {
        for cache in CacheOutcome::ALL {
            assert_eq!(RestoreNote::unpack(cache as u64), RestoreNote { cache, ..Default::default() });
            for from in RestoreSource::ALL {
                let n = RestoreNote { cache, from, loss: None };
                assert_eq!(RestoreNote::unpack(n.pack()), n);
                for reason in LossReason::LOST {
                    let n = RestoreNote { loss: Some(LossNote { reason, at: 4_194_303, tokens: 1 }), ..n };
                    assert_eq!(RestoreNote::unpack(n.pack()), n);
                }
            }
        }
        // More than the word has room for counts as the most it can say.
        let huge = RestoreNote { loss: Some(LossNote { reason: LossReason::Differs, at: 1, tokens: u64::MAX }), ..Default::default() };
        assert_eq!(RestoreNote::unpack(huge.pack()).loss, Some(LossNote { reason: LossReason::Differs, at: 1, tokens: 4_194_303 }));
        for source in DraftSource::ALL {
            assert_eq!(StepNote::unpack(source as u64), StepNote { source, ..Default::default() });
            let n = StepNote { source, waited: true, graph_us: 1_234_567 };
            assert_eq!(StepNote::unpack(n.pack()), n);
        }
        let long = StepNote { graph_us: u64::MAX, ..Default::default() };
        assert_eq!(StepNote::unpack(long.pack()), StepNote { graph_us: u64::MAX >> 16, ..long }, "no other field changes");
    }

    /// The hot-path budget of ADR-007: < 0.5 % of a 9 ms step is 45 µs; a record costs well under 1 µs.
    #[test]
    fn pushing_a_record_is_far_below_the_overhead_budget() {
        let r = SpanRing::new(1 << 14);
        let n = 200_000u64;
        let t = std::time::Instant::now();
        for i in 0..n {
            r.push(&span(i));
        }
        let per = t.elapsed().as_nanos() as f64 / n as f64;
        assert!(per < 5_000.0, "{per} ns per record");
    }
}

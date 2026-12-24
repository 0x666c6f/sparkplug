//! Why a stream stood still (ADR-007): the time between two tokens of a stream, split by what the engine did in it.
//!
//! The engine's thread does one thing at a time and leaves a span for each, in order. So the work done up to a point
//! is one sum per cause, and what happened between two tokens of a stream is the difference of two such sums, however
//! many spans lie between them. Nothing here runs on the engine's thread: a reader of the ring hands the spans over.
//!
//! A gap runs from the end of the step that made a stream's last token to the end of the step that makes its next one.
//! Of it, the stream's own step is no loss, as far as it took its usual time: the median of the last programs of its
//! shape (entries and rows). The rest is lost, and has a cause or is `unknown`.
use std::collections::HashMap;
use std::fmt::Write as _;

use super::ring::{RestoreNote, RestoreSource, Span, SpanKind, SpanRing, StepNote, StepShapeWord};
use super::smooth::Smoothness;
use super::us_to_secs;
use crate::backend::SPK_MAX_BATCH;

/// A gap is a long pause from here on, if at least half of it is lost: a tenth of a second is when a reader sees text
/// stop, and a program that always takes this long is slow, not a pause.
pub const LONG_PAUSE_US: u64 = 100_000;

/// What the engine did while a stream waited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PauseCause {
    /// It read the prompts of other requests.
    Prompt = 0,
    /// It gave a request a slot: the look-up, a copy within the slots, and saving what the slot held.
    Slot = 1,
    /// The same, with a restore from the RAM tier.
    Ram = 2,
    /// The same, with a restore from the SSD.
    Ssd = 3,
    /// It captured a step program as a graph.
    Graph = 4,
    /// A step took longer than its shape usually does.
    SlowStep = 5,
    /// It ran the usual steps of streams in other programs.
    OtherSteps = 6,
    /// The client had not read what was there, and its stream was left out.
    Client = 7,
    /// No span says.
    Unknown = 8,
}

impl PauseCause {
    pub const COUNT: usize = 9;
    pub const ALL: [PauseCause; Self::COUNT] = [
        PauseCause::Prompt,
        PauseCause::Slot,
        PauseCause::Ram,
        PauseCause::Ssd,
        PauseCause::Graph,
        PauseCause::SlowStep,
        PauseCause::OtherSteps,
        PauseCause::Client,
        PauseCause::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PauseCause::Prompt => "prompt",
            PauseCause::Slot => "slot",
            PauseCause::Ram => "restore_ram",
            PauseCause::Ssd => "restore_ssd",
            PauseCause::Graph => "graph",
            PauseCause::SlowStep => "slow_step",
            PauseCause::OtherSteps => "other_steps",
            PauseCause::Client => "client",
            PauseCause::Unknown => "unknown",
        }
    }
}

/// The time between two tokens of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pause {
    pub request: u64,
    /// When the step that ended it was over, µs since the epoch.
    pub end_us: u64,
    pub gap_us: u64,
    /// The part of it that is lost, by [`PauseCause`].
    pub by: [u64; PauseCause::COUNT],
    /// Prompt rows that were read in it.
    pub rows: u64,
    /// Streams that decoded in the round that ended it.
    pub streams: u8,
}

fn sum(by: &[u64; PauseCause::COUNT]) -> u64 {
    by.iter().fold(0, |sum, us| sum.saturating_add(*us))
}

impl Pause {
    /// All of it but the usual time of the stream's own step.
    pub fn lost_us(&self) -> u64 {
        sum(&self.by)
    }

    pub fn is_long(&self) -> bool {
        self.gap_us >= LONG_PAUSE_US && self.lost_us().saturating_mul(2) >= self.gap_us
    }

    /// The cause that took the most of it, of two alike the first.
    pub fn cause(&self) -> PauseCause {
        PauseCause::ALL.into_iter().rev().max_by_key(|&c| self.by[c as usize]).unwrap_or(PauseCause::Unknown)
    }
}

/// The programs of a shape whose median is its usual time.
const USUAL: usize = 15;
const ENTRIES: usize = SPK_MAX_BATCH as usize;
const ROWS: usize = 8;

/// The times of the last programs of one shape.
#[derive(Debug, Clone, Copy, Default)]
struct Times {
    us: [u32; USUAL],
    n: usize,
}

impl Times {
    fn median(&self) -> Option<u64> {
        let mut known = self.us;
        let known = &mut known[..self.n.min(USUAL)];
        known.sort_unstable();
        (!known.is_empty()).then(|| known[(known.len() - 1) / 2] as u64)
    }

    fn push(&mut self, us: u64) {
        self.us[self.n % USUAL] = us.min(u32::MAX as u64) as u32;
        self.n += 1;
    }
}

/// The work done up to a point.
#[derive(Debug, Clone, Copy, Default)]
struct Work {
    us: [u64; PauseCause::COUNT],
    rows: u64,
}

/// A stream at its last token.
#[derive(Debug, Clone, Copy)]
struct Stream {
    end: u64,
    before: Work,
}

/// Turns the spans of an engine into the gaps of its streams. Feed it every span, in the order of the ring.
#[derive(Debug)]
pub struct Pauses {
    done: Work,
    streams: HashMap<u64, Stream>,
    /// By entries and rows.
    usual: Box<[Times]>,
    /// Start of the last prefill pass and what of it is counted: its segments have a span each.
    pass: (u64, u64),
    /// Start and end of the last step program, and its usual time: every stream in it has a span.
    program: (u64, u64),
    program_usual: u64,
}

impl Default for Pauses {
    fn default() -> Pauses {
        let usual = vec![Times::default(); ENTRIES * ROWS].into_boxed_slice();
        Pauses { done: Work::default(), streams: HashMap::new(), usual, pass: (u64::MAX, 0), program: (u64::MAX, 0), program_usual: 0 }
    }
}

impl Pauses {
    /// The gap that `s` ends, if it is a step that made a stream's next token.
    pub fn apply(&mut self, s: &Span) -> Option<Pause> {
        match s.kind {
            SpanKind::Restore => {
                let cause = match RestoreNote::unpack(s.args[3]).from {
                    RestoreSource::Nothing | RestoreSource::Slot => PauseCause::Slot,
                    RestoreSource::Ram => PauseCause::Ram,
                    RestoreSource::Ssd => PauseCause::Ssd,
                };
                self.add(cause, s.dur_us);
            }
            SpanKind::PrefillChunk => {
                let counted = if self.pass.0 == s.start_us { self.pass.1 } else { 0 };
                self.add(PauseCause::Prompt, s.dur_us.saturating_sub(counted));
                self.pass = (s.start_us, counted.max(s.dur_us));
                self.done.rows = self.done.rows.saturating_add(s.args[1]);
            }
            SpanKind::FirstToken => {
                self.program(s);
                self.streams.insert(s.request, Stream { end: s.start_us.saturating_add(s.dur_us), before: self.done });
            }
            SpanKind::DecodeStep => {
                self.program(s);
                return self.step(s);
            }
            SpanKind::Finished => {
                self.streams.remove(&s.request);
            }
            SpanKind::QueueWait | SpanKind::BatchStep | SpanKind::TraceParent | SpanKind::Submitted => {}
        }
        None
    }

    /// Spans are missing before the next one: nobody knows when a stream had its last token, so the gap that is open
    /// now is not told.
    pub fn lost(&mut self) {
        self.streams.clear();
    }

    fn add(&mut self, cause: PauseCause, us: u64) {
        let sum = &mut self.done.us[cause as usize];
        *sum = sum.saturating_add(us);
    }

    /// The program that `s` is one stream's part of.
    fn program(&mut self, s: &Span) {
        let this = (s.start_us, s.start_us.saturating_add(s.dur_us));
        if self.program == this {
            return;
        }
        let (w, note) = (StepShapeWord::unpack(s.args[1]), StepNote::unpack(s.args[3]));
        let graph = note.graph_us.min(s.dur_us);
        let ran = s.dur_us - graph;
        let shape = (1..=ENTRIES).contains(&(w.graph_batch as usize)) && (1..=ROWS).contains(&(w.rows as usize));
        let mut usual = ran;
        if shape {
            let times = &mut self.usual[(w.graph_batch as usize - 1) * ROWS + w.rows as usize - 1];
            // The first of a shape is all there is to go by.
            usual = times.median().unwrap_or(ran).min(ran);
            times.push(ran);
        }
        self.add(PauseCause::Graph, graph);
        self.add(PauseCause::SlowStep, ran - usual);
        self.add(PauseCause::OtherSteps, usual);
        (self.program, self.program_usual) = (this, usual);
    }

    fn step(&mut self, s: &Span) -> Option<Pause> {
        let now = Stream { end: self.program.1, before: self.done };
        let last = self.streams.insert(s.request, now)?;
        let gap_us = now.end.saturating_sub(last.end);
        let mut by: [u64; PauseCause::COUNT] = std::array::from_fn(|c| self.done.us[c].saturating_sub(last.before.us[c]));
        // The stream's own step is among the usual ones.
        let others = &mut by[PauseCause::OtherSteps as usize];
        *others = others.saturating_sub(self.program_usual);
        let (lost, told) = (gap_us.saturating_sub(self.program_usual), sum(&by));
        by[PauseCause::Unknown as usize] = lost.saturating_sub(told);
        if StepNote::unpack(s.args[3]).waited {
            // Whatever else went on, the stream did not wait for it.
            by = [0; PauseCause::COUNT];
            by[PauseCause::Client as usize] = lost;
        }
        let rows = self.done.rows.saturating_sub(last.before.rows);
        Some(Pause { request: s.request, end_us: now.end, gap_us, by, rows, streams: StepShapeWord::unpack(s.args[1]).batch })
    }
}

/// The long pauses of an engine's life.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PauseTotals {
    /// By the cause that took the most of each.
    pub pauses: [u64; PauseCause::COUNT],
    /// The time lost in them, each part with its own cause.
    pub lost_us: [u64; PauseCause::COUNT],
    /// Spans that were overwritten before anybody asked: what they would have said is in none of the figures.
    pub spans_lost: u64,
}

impl PauseTotals {
    pub fn add(&mut self, p: &Pause) {
        self.pauses[p.cause() as usize] += 1;
        self.lost_us.iter_mut().zip(p.by).for_each(|(sum, us)| *sum = sum.saturating_add(us));
    }

    pub(super) fn render(&self, out: &mut String) {
        let mut counter = |name: &str, help: &str, value: &dyn Fn(PauseCause) -> String| {
            let _ = writeln!(out, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} counter");
            for c in PauseCause::ALL {
                let _ = writeln!(out, "sparkplug_{name}{{cause=\"{}\"}} {}", c.name(), value(c));
            }
        };
        counter("stream_pauses_total", "Long pauses between two tokens of a stream (0.1 s or more, at least half of it lost), by main cause.", &|c| {
            self.pauses[c as usize].to_string()
        });
        counter("stream_pause_lost_seconds_total", "Time that streams lost in long pauses, by what the engine did meanwhile.", &|c| {
            us_to_secs(self.lost_us[c as usize])
        });
        let _ = writeln!(
            out,
            "# HELP sparkplug_stream_pause_spans_missed_total Spans overwritten before a scrape read them: pauses among them are not counted.\n\
             # TYPE sparkplug_stream_pause_spans_missed_total counter\nsparkplug_stream_pause_spans_missed_total {}",
            self.spans_lost
        );
    }
}

/// What `/metrics` works out from the spans, with its place in the ring.
#[derive(Debug, Default)]
pub(super) struct Follower {
    cursor: u64,
    pauses: Pauses,
    totals: PauseTotals,
    pub(super) smoothness: Smoothness,
}

impl Follower {
    pub(super) fn follow(&mut self, ring: &SpanRing) -> PauseTotals {
        let mut spans = Vec::new();
        let lost = ring.read_from(&mut self.cursor, &mut spans);
        if lost > 0 {
            self.totals.spans_lost += lost;
            self.pauses.lost();
            self.smoothness.lost();
        }
        for s in &spans {
            let gap = self.pauses.apply(s);
            self.smoothness.apply(s, gap.as_ref());
            if let Some(p) = gap.filter(Pause::is_long) {
                self.totals.add(&p);
            }
        }
        self.totals
    }
}

#[cfg(test)]
mod tests;

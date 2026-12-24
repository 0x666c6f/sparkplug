//! How evenly the streams write, by how many of them there are (ADR-007).
//!
//! A step gives a stream one *piece* of text: one token, or several where drafts were accepted. The client sees pieces,
//! so what is measured is the time between two of them ([`super::Pause::gap_us`]) and how many tokens a piece has, not a
//! time per token that nobody waited for. Like the causes of pauses, this is worked out from the spans by their reader.
use std::collections::HashMap;
use std::fmt::Write as _;

use super::hist::{HistSnapshot, Histogram};
use super::pauses::Pause;
use super::ring::{Span, SpanKind, StepNote, StepShapeWord};
use super::{histogram_header, render_hist, us_to_secs};

/// Upper ends of the classes that the numbers of streams on `/metrics` fall in: 1, 2, 3 and 4, 5 to 8, 9 to 16.
const CLASSES: [u8; 5] = [1, 2, 4, 8, 16];

/// Upper bounds (µs) of the time between two pieces: at most half as much again from one to the next up to half a second,
/// where the steps of one to sixteen streams and the passes of a prompt are, then up to half a minute.
const GAP_BUCKETS_US: &[u64] = &[
    5_000, 7_500, 10_000, 15_000, 20_000, 25_000, 30_000, 35_000, 40_000, 50_000, 60_000, 70_000, 85_000, 100_000, 125_000, 150_000, 200_000, 250_000, 300_000,
    400_000, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000, 30_000_000,
];

/// Upper bounds of a ratio, in millionths, so that a page writes it as it writes µs in seconds.
const RATIO_BUCKETS: &[u64] = &[100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 700_000, 800_000, 900_000, 950_000, 1_000_000];

const MINUTE_US: u64 = 60_000_000;
/// The minutes that the longest gap is looked for in, the one that runs included.
const MAX_MINUTES: usize = 5;

fn class(streams: u8) -> usize {
    CLASSES.iter().position(|&to| streams <= to).unwrap_or(CLASSES.len() - 1)
}

/// Streams that write together are compared over windows of this length.
pub const FAIR_WINDOW_US: u64 = 10_000_000;

/// How unequal the streams were that wrote through a whole window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fairness {
    /// The end of the window, µs since the epoch.
    pub end_us: u64,
    pub streams: u8,
    /// Tokens of the slowest stream ÷ those of the median one: 1 if all wrote alike. The median of an even number is the
    /// mean of the two in the middle.
    pub ratio: f64,
}

#[derive(Debug, Clone, Copy)]
struct Share {
    /// When its first token was there.
    since: u64,
    tokens: u64,
    waited: bool,
}

/// Compares the streams that write together. Feed it every span, in the order of the ring.
#[derive(Debug, Default)]
pub struct Shares {
    /// The number of the window that runs.
    window: u64,
    streams: HashMap<u64, Share>,
}

impl Shares {
    /// The window that `s` ends, if two streams or more wrote through all of it. One that had to wait for its client is no
    /// measure of the engine, and neither is one that got nothing in ten seconds: that is a pause, and is counted as one.
    pub fn apply(&mut self, s: &Span) -> Option<Fairness> {
        let (first, step) = (s.kind == SpanKind::FirstToken, s.kind == SpanKind::DecodeStep);
        if s.kind == SpanKind::Finished {
            self.streams.remove(&s.request);
        }
        if !first && !step {
            return None;
        }
        let end = s.start_us.saturating_add(s.dur_us);
        let over = (end / FAIR_WINDOW_US > self.window).then(|| self.close(end / FAIR_WINDOW_US)).flatten();
        let share = self.streams.entry(s.request).or_insert(Share { since: end, tokens: 0, waited: false });
        share.tokens += StepShapeWord::unpack(s.args[1]).n_emit as u64;
        share.waited |= StepNote::unpack(s.args[3]).waited;
        over
    }

    /// Spans are missing before the next one, and with them tokens: the window that runs says nothing.
    pub fn lost(&mut self) {
        self.streams.clear();
    }

    fn close(&mut self, next: u64) -> Option<Fairness> {
        let start = std::mem::replace(&mut self.window, next) * FAIR_WINDOW_US;
        let through = |s: &&Share| s.since <= start && s.tokens > 0 && !s.waited;
        let mut tokens: Vec<u64> = self.streams.values().filter(through).map(|s| s.tokens).collect();
        self.streams.values_mut().for_each(|s| (s.tokens, s.waited) = (0, false));
        tokens.sort_unstable();
        let n = tokens.len();
        (n > 1).then(|| Fairness {
            end_us: start + FAIR_WINDOW_US,
            streams: n.min(u8::MAX as usize) as u8,
            ratio: 2.0 * tokens[0] as f64 / (tokens[(n - 1) / 2] + tokens[n / 2]) as f64,
        })
    }
}

/// What the streams of one class had.
#[derive(Debug, Clone)]
struct Class {
    gaps: HistSnapshot,
    tokens: u64,
    /// The longest gap of each of the last minutes, with the minute's number.
    longest: [(u64, u64); MAX_MINUTES],
    fairness: HistSnapshot,
}

/// The smoothness of an engine's streams over its life.
#[derive(Debug)]
pub(super) struct Smoothness {
    classes: [Class; CLASSES.len()],
    shares: Shares,
}

impl Default for Smoothness {
    fn default() -> Smoothness {
        let class = |_| Class {
            gaps: Histogram::new(GAP_BUCKETS_US).snapshot(),
            tokens: 0,
            longest: Default::default(),
            fairness: Histogram::new(RATIO_BUCKETS).snapshot(),
        };
        Smoothness { classes: std::array::from_fn(class), shares: Shares::default() }
    }
}

impl Smoothness {
    /// `gap` is the one that `s` ended, if it did.
    pub(super) fn apply(&mut self, s: &Span, gap: Option<&Pause>) {
        if let Some(p) = gap {
            let c = &mut self.classes[class(p.streams)];
            c.gaps.observe(p.gap_us);
            c.tokens += StepShapeWord::unpack(s.args[1]).n_emit as u64;
            let minute = p.end_us / MINUTE_US;
            let longest = &mut c.longest[minute as usize % MAX_MINUTES];
            *longest = (minute, if longest.0 == minute { longest.1.max(p.gap_us) } else { p.gap_us });
        }
        if let Some(f) = self.shares.apply(s) {
            self.classes[class(f.streams)].fairness.observe((f.ratio * 1e6).round() as u64);
        }
    }

    pub(super) fn lost(&mut self) {
        self.shares.lost();
    }

    pub(super) fn render(&self, now_us: u64, out: &mut String) {
        let label = |i: usize| format!("streams=\"{}\"", CLASSES[i]);
        let classes = || self.classes.iter().enumerate();
        let name = "stream_gap_seconds";
        histogram_header(out, name, "Time between two pieces of text of a stream, by the streams that decoded with it (at most so many).");
        classes().for_each(|(i, c)| render_hist(out, name, &label(i), &c.gaps, true));
        let name = "stream_piece_tokens_total";
        let _ = writeln!(out, "# HELP sparkplug_{name} Tokens of the pieces that ended these gaps.\n# TYPE sparkplug_{name} counter");
        for (i, c) in classes() {
            let _ = writeln!(out, "sparkplug_{name}{{{}}} {}", label(i), c.tokens);
        }
        let name = "stream_gap_max_seconds";
        let _ = writeln!(out, "# HELP sparkplug_{name} The longest of these gaps in the last five minutes.\n# TYPE sparkplug_{name} gauge");
        let minute = now_us / MINUTE_US;
        for (i, c) in classes() {
            let longest = c.longest.iter().filter(|(of, _)| of + MAX_MINUTES as u64 > minute).map(|(_, us)| *us).max();
            let _ = writeln!(out, "sparkplug_{name}{{{}}} {}", label(i), us_to_secs(longest.unwrap_or(0)));
        }
        let name = "stream_fairness_ratio";
        histogram_header(out, name, "Tokens of the slowest stream / those of the median one, of streams that wrote together for ten seconds.");
        // One stream has nobody to be compared with.
        classes().skip(1).for_each(|(i, c)| render_hist(out, name, &label(i), &c.fairness, true));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{Telemetry, TelemetryConfig};

    const SECOND: u64 = 1_000_000;

    /// A piece of `tokens` for `request` that is there at `end`, from a step of 20 ms beside `streams` in all.
    fn piece(request: u64, end: u64, tokens: u8, streams: u8) -> Span {
        let shape = StepShapeWord { batch: streams, graph_batch: streams, k: 0, rows: 1, n_emit: tokens, n_acc: tokens - 1 };
        let args = [0, shape.pack(), 0, StepNote::default().pack()];
        Span { kind: SpanKind::DecodeStep, mode: 0, slot: 0, request, start_us: end - 20_000, dur_us: 20_000, args }
    }

    fn first(request: u64, end: u64) -> Span {
        Span { kind: SpanKind::FirstToken, ..piece(request, end, 1, 1) }
    }

    /// Streams that write a piece of so many tokens each second from 5 s on, up to `to` s.
    fn writing(rates: &[u8], to: u64) -> Vec<Span> {
        let n = rates.len() as u8;
        let at = |s: u64| rates.iter().zip(1..).map(move |(&tokens, id)| if s == 5 { first(id, s * SECOND) } else { piece(id, s * SECOND, tokens, n) });
        (5..=to).flat_map(at).collect()
    }

    fn fairness(spans: &[Span]) -> Vec<(u64, u8, f64)> {
        let mut shares = Shares::default();
        spans.iter().filter_map(|s| shares.apply(s)).map(|f| (f.end_us / SECOND, f.streams, f.ratio)).collect()
    }

    /// Streams of 1, 2, 2 and 4 tokens a second. The window from 0 to 10 s they began in does not count.
    #[test]
    fn the_slowest_stream_is_compared_with_the_median_one() {
        assert_eq!(fairness(&writing(&[1, 2, 2, 4], 30)), [(20, 4, 0.5), (30, 4, 0.5)]);
        assert_eq!(fairness(&writing(&[3, 3, 3], 20)), [(20, 3, 1.0)]);
        assert_eq!(fairness(&writing(&[1, 3], 20)), [(20, 2, 0.5)], "half of the mean of the two");
        assert_eq!(fairness(&writing(&[2], 40)), [], "alone");
    }

    #[test]
    fn only_streams_that_wrote_all_the_time_are_compared() {
        // The third comes in at 12 s, the second ends at 25 s.
        let mut spans = writing(&[2, 2], 24);
        spans.extend((12..=24).map(|s| if s == 12 { first(3, s * SECOND) } else { piece(3, s * SECOND, 1, 3) }));
        spans.push(Span { kind: SpanKind::Finished, ..piece(2, 24 * SECOND, 1, 3) });
        spans.extend((25..=40).flat_map(|s| [piece(1, s * SECOND, 2, 2), piece(3, s * SECOND, 1, 2)]));
        spans.sort_by_key(|s| s.start_us);
        assert_eq!(fairness(&spans), [(20, 2, 1.0), (30, 2, 1.0 / 1.5), (40, 2, 1.0 / 1.5)]);
    }

    #[test]
    fn a_stream_whose_client_does_not_read_is_no_slow_stream() {
        let mut spans = writing(&[2, 2, 1], 30);
        let late = spans.iter_mut().find(|s| s.request == 3 && s.start_us > 15 * SECOND).unwrap();
        late.args[3] = StepNote { waited: true, ..StepNote::default() }.pack();
        assert_eq!(fairness(&spans), [(20, 2, 1.0), (30, 3, 0.5)]);
        // It gets nothing at all from 10 to 20 s.
        spans.retain(|s| s.request != 3 || !(10 * SECOND..20 * SECOND).contains(&(s.start_us + s.dur_us)));
        assert_eq!(fairness(&spans)[0], (20, 2, 1.0));
    }

    #[test]
    fn a_window_with_spans_missing_says_nothing() {
        let spans = writing(&[1, 2], 40);
        let mut shares = Shares::default();
        let mut told = vec![];
        for s in &spans {
            if s.start_us + s.dur_us == 25 * SECOND && s.request == 1 {
                shares.lost();
            }
            told.extend(shares.apply(s).map(|f| f.end_us / SECOND));
        }
        assert_eq!(told, [20, 40]);
    }

    /// Four streams get a piece of three tokens every 50 ms, twenty times; then one prompt holds them for 700 ms.
    #[test]
    fn the_page_has_the_gaps_by_the_number_of_streams() {
        let tel = Telemetry::new(TelemetryConfig { ring_capacity: 1 << 10, ..TelemetryConfig::default() });
        let put = |spans: Vec<Span>| spans.iter().for_each(|s| tel.ring.push(s));
        put((1..=4).map(|r| first(r, SECOND)).collect());
        put((1..=20).flat_map(|i| (1..=4).map(move |r| piece(r, SECOND + i * 50_000, 3, 4))).collect());
        put((1..=4).map(|r| piece(r, 2_700_000, 1, 4)).collect());
        put(vec![piece(1, 2_720_000, 1, 1)]);
        let render = || {
            let mut page = String::new();
            tel.render_prometheus(&mut page);
            page
        };
        let page = render();
        let has = |line: &str| assert!(page.lines().any(|l| l == format!("sparkplug_{line}")), "{line} is not in\n{page}");
        has("stream_gap_seconds_bucket{streams=\"4\",le=\"0.04\"} 0");
        has("stream_gap_seconds_bucket{streams=\"4\",le=\"0.05\"} 80");
        has("stream_gap_seconds_bucket{streams=\"4\",le=\"0.5\"} 80");
        has("stream_gap_seconds_bucket{streams=\"4\",le=\"0.75\"} 84");
        has("stream_gap_seconds_count{streams=\"4\"} 84");
        has("stream_gap_seconds_sum{streams=\"4\"} 6.8");
        has("stream_piece_tokens_total{streams=\"4\"} 244");
        has("stream_gap_max_seconds{streams=\"4\"} 0.7");
        has("stream_gap_seconds_count{streams=\"1\"} 1");
        has("stream_gap_max_seconds{streams=\"1\"} 0.02");
        has("stream_gap_max_seconds{streams=\"16\"} 0");
        has("stream_fairness_ratio_count{streams=\"4\"} 0");
        assert!(!page.contains("stream_fairness_ratio_count{streams=\"1\"}"));
        // Five classes of 29 buckets, +Inf, sum and count; their tokens and longest gaps; four classes of 11 buckets.
        let ours = ["stream_gap_", "stream_piece_", "stream_fairness_"];
        let lines = page.lines().filter(|l| ours.iter().any(|name| l.starts_with(&format!("sparkplug_{name}")))).count();
        assert_eq!(lines, 5 * 32 + 5 + 5 + 4 * 14, "whatever the load, the page has so many lines of these");
        assert_eq!(render().matches("sparkplug_stream_gap_seconds_count{streams=\"4\"} 84\n").count(), 1, "a second page counts nothing again");
    }

    #[test]
    fn the_longest_gap_is_forgotten_after_five_minutes() {
        let mut s = Smoothness::default();
        let mut pauses = super::super::Pauses::default();
        let mut put = |span: Span| {
            let gap = pauses.apply(&span);
            s.apply(&span, gap.as_ref());
        };
        put(first(1, SECOND));
        put(piece(1, 10 * SECOND, 1, 2));
        put(piece(1, 12 * SECOND, 1, 2));
        (1..=5).for_each(|m| put(piece(1, 12 * SECOND + m * MINUTE_US, 1, 1)));
        let longest = |now: u64, streams: u8| {
            let mut page = String::new();
            s.render(now, &mut page);
            let line = format!("sparkplug_stream_gap_max_seconds{{streams=\"{streams}\"}} ");
            page.lines().find_map(|l| l.strip_prefix(&line)).unwrap().to_string()
        };
        assert_eq!((longest(20 * SECOND, 2), longest(299 * SECOND, 2), longest(300 * SECOND, 2)), ("9".into(), "9".into(), "0".into()));
        assert_eq!((longest(320 * SECOND, 1), longest(700 * SECOND, 1)), ("60".into(), "0".into()));
    }

    #[test]
    fn a_page_fair_and_unfair_streams_are_in_the_histogram() {
        let mut s = Smoothness::default();
        writing(&[1, 2, 2, 4], 30).iter().for_each(|x| s.apply(x, None));
        let mut page = String::new();
        s.render(0, &mut page);
        for line in ["bucket{streams=\"4\",le=\"0.4\"} 0", "bucket{streams=\"4\",le=\"0.5\"} 2", "sum{streams=\"4\"} 1", "count{streams=\"4\"} 2"] {
            assert!(page.contains(&format!("sparkplug_stream_fairness_ratio_{line}\n")), "{line} is not in\n{page}");
        }
    }
}

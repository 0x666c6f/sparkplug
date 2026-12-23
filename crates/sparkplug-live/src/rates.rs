//! Tokens and rows per second.
//!
//! The engine's thread runs one thing after the other: programs that decode and passes that read prompts. Each kind has a
//! [`Track`]. What a program produced counts as spread evenly over the time it ran, so a window that cuts through a program takes
//! its share of it, and a steady run gives its exact rate whatever the window.
use crate::schema::Rate;

/// Seconds in the engine's clock.
pub(crate) const SECOND: u64 = 1_000_000;
/// The windows of `now`, of the busy share, and of `mean60`.
const NOW: usize = 0;
const BUSY: usize = 1;
const MINUTE: usize = 2;
const SPANS: [u64; 3] = [2 * SECOND, 10 * SECOND, 60 * SECOND];
/// `ewma10` forgets with this time constant, in seconds.
const TAU: f64 = 10.0;
/// Programs a track remembers. 60 s of decoding are 3,300 at one stream and 2,700 at sixteen; a model that is ten times as fast
/// still fits. Beyond that the windows get shorter.
const CAPACITY: usize = 1 << 15;

/// One program or one pass: when it ran, what it produced and what it read.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Run {
    pub start: u64,
    pub end: u64,
    /// Tokens, or rows of a prompt.
    pub amount: u64,
    /// Bytes read from memory, where the model of the step knows them.
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Sum {
    time: u64,
    amount: u64,
    bytes: u64,
}

impl Sum {
    fn add(&mut self, r: Run) {
        *self = Sum { time: self.time + (r.end - r.start), amount: self.amount + r.amount, bytes: self.bytes + r.bytes };
    }

    fn take(&mut self, r: Run) {
        *self = Sum { time: self.time - (r.end - r.start), amount: self.amount - r.amount, bytes: self.bytes - r.bytes };
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Window {
    /// The oldest run that is not wholly before the window, counted from the first run ever, and the sum of the runs from there on.
    tail: u64,
    sum: Sum,
    /// Start of the first run after a pause as long as the window.
    began: u64,
}

/// What ran within a window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Within {
    /// Microseconds that something ran.
    pub time: f64,
    pub amount: f64,
    pub bytes: f64,
    /// Length of the window: shorter than asked for when the work began within it.
    pub span: f64,
}

pub(crate) struct Track {
    runs: Box<[Run]>,
    written: u64,
    windows: [Window; 3],
    /// Everything since the start.
    total: Sum,
    last: Run,
}

impl Default for Track {
    fn default() -> Self {
        Track { runs: vec![Run::default(); CAPACITY].into(), written: 0, windows: Default::default(), total: Sum::default(), last: Run::default() }
    }
}

impl Track {
    fn run(&self, i: u64) -> Run {
        self.runs[i as usize % CAPACITY]
    }

    pub fn total(&self) -> u64 {
        self.total.amount
    }

    #[cfg(test)]
    pub fn runs(&self) -> u64 {
        self.written
    }

    /// Runs come in the order they ran. Those that begin together are parts of one, whose time counts once: a pass over several
    /// prompts is on record once for each of them.
    pub fn push(&mut self, r: Run) {
        let mut r = Run { end: r.end.max(r.start + 1), ..r };
        if self.written > 0 && r.start == self.last.start {
            let before = self.take_back();
            r = Run { start: r.start, end: r.end.max(before.end), amount: before.amount + r.amount, bytes: before.bytes + r.bytes };
        }
        for i in 0..self.windows.len() {
            if self.written - self.windows[i].tail == CAPACITY as u64 {
                self.forget(i);
            }
            let w = &mut self.windows[i];
            if self.written == 0 || r.start >= self.last.end + SPANS[i] {
                w.began = r.start;
            }
            w.sum.add(r);
        }
        self.total.add(r);
        self.runs[self.written as usize % CAPACITY] = r;
        self.written += 1;
        self.last = r;
    }

    /// The last run, which is as if it had not come.
    fn take_back(&mut self) -> Run {
        let r = self.last;
        self.written -= 1;
        for w in &mut self.windows {
            if w.tail > self.written {
                w.tail = self.written; // it had left this window already
            } else {
                w.sum.take(r);
            }
        }
        self.total.take(r);
        self.last = if self.written > 0 { self.run(self.written - 1) } else { Run::default() };
        r
    }

    /// Takes the oldest run out of window `i`.
    fn forget(&mut self, i: usize) {
        let r = self.run(self.windows[i].tail);
        let w = &mut self.windows[i];
        w.sum.take(r);
        w.tail += 1;
    }

    /// Up to when it is known what ran. The program under way is not on record before it ends, so while work goes on the record ends
    /// with the last run; it is overdue once one and a half times as long as that has passed.
    pub fn known_until(&self, now: u64, idle: bool) -> u64 {
        let (last, open) = (self.last, now.saturating_sub(self.last.end));
        if idle || self.written == 0 {
            now
        } else {
            last.end + open.saturating_sub((last.end - last.start) * 3 / 2)
        }
    }

    /// What ran in the window that ends at `until`, which is not before the last run's end.
    fn within(&mut self, i: usize, until: u64) -> Within {
        let from = until.saturating_sub(SPANS[i]);
        while self.windows[i].tail < self.written && self.run(self.windows[i].tail).end <= from {
            self.forget(i);
        }
        let w = self.windows[i];
        let mut out = Within { time: w.sum.time as f64, amount: w.sum.amount as f64, bytes: w.sum.bytes as f64, span: 0.0 };
        let mut begin = from.max(w.began);
        if w.tail < self.written {
            let r = self.run(w.tail);
            if r.start < from {
                let outside = (from - r.start) as f64 / (r.end - r.start) as f64;
                out.time -= (from - r.start) as f64;
                out.amount -= outside * r.amount as f64;
                out.bytes -= outside * r.bytes as f64;
            } else if self.written - w.tail == CAPACITY as u64 {
                begin = begin.max(r.start); // what ran before is forgotten
            }
        }
        out.span = until.saturating_sub(begin).max(1) as f64;
        out
    }
}

/// What one tick says of a track.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Speed {
    pub rate: Rate,
    pub busy_ratio: f64,
    /// Of the last two seconds.
    pub now: Within,
}

/// The rate of the programs that decode: tokens per second of time.
#[derive(Default)]
pub(crate) struct Decoding {
    pub track: Track,
    ewma: f64,
    /// Total and time at the last tick.
    seen: (u64, u64),
}

impl Decoding {
    pub fn read(&mut self, now: u64, idle: bool) -> Speed {
        let until = self.track.known_until(now, idle);
        let (total, at) = self.seen;
        if until > at {
            let dt = (until - at) as f64 / SECOND as f64;
            let x = (self.track.total() - total) as f64 / dt;
            self.ewma += (1.0 - (-dt / TAU).exp()) * (x - self.ewma);
            self.seen = (self.track.total(), until);
        }
        let per_s = |w: Within| w.amount * SECOND as f64 / w.span;
        let (now, busy, minute) = (self.track.within(NOW, until), self.track.within(BUSY, until), self.track.within(MINUTE, until));
        Speed { rate: Rate { now: Some(per_s(now)), ewma10: Some(self.ewma), mean60: Some(per_s(minute)) }, busy_ratio: busy_ratio(busy, until), now }
    }
}

/// The rate of the passes that read prompts: rows per second *spent reading*, so that it says how fast the engine reads and not how
/// much there was to read.
#[derive(Default)]
pub(crate) struct Prompts {
    pub track: Track,
    ewma: Option<f64>,
    seen: Sum,
}

impl Prompts {
    pub fn read(&mut self, now: u64) -> Speed {
        let until = now.max(self.track.last.end);
        let t = self.track.total;
        let (rows, time) = ((t.amount - self.seen.amount) as f64, (t.time - self.seen.time) as f64 / SECOND as f64);
        if time > 0.0 {
            let x = rows / time;
            let r = self.ewma.unwrap_or(x);
            self.ewma = Some(r + (1.0 - (-time / TAU).exp()) * (x - r));
            self.seen = t;
        }
        let speed = |w: Within| (w.time > 0.0).then(|| w.amount * SECOND as f64 / w.time);
        let (now, busy, minute) = (self.track.within(NOW, until), self.track.within(BUSY, until), self.track.within(MINUTE, until));
        Speed { rate: Rate { now: speed(now), ewma10: self.ewma, mean60: speed(minute) }, busy_ratio: busy_ratio(busy, until), now }
    }
}

/// The share of the last ten seconds that something ran, or of the time since the engine started.
fn busy_ratio(w: Within, until: u64) -> f64 {
    (w.time / SPANS[BUSY].min(until.max(1)) as f64).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Programs of `took` µs with `gap` µs between them, from `start` until `end`.
    fn steady(t: &mut Track, start: u64, end: u64, took: u64, gap: u64, amount: u64) -> u64 {
        let mut at = start;
        while at + took <= end {
            t.push(Run { start: at, end: at + took, amount, bytes: 10 * amount });
            at += took + gap;
        }
        t.last.end
    }

    fn near(got: Option<f64>, want: f64) {
        let got = got.unwrap();
        assert!((got / want - 1.0).abs() < 1e-3, "{got} is not {want} within 0.1 %");
    }

    /// Sixteen tokens every 45 ms with ticks four times a second at odd times: every measure says 355.2 tok/s.
    #[test]
    fn the_rates_of_a_steady_run_are_exact() {
        let mut d = Decoding::default();
        let (took, gap, tokens) = (45_000, 45, 16);
        let want = tokens as f64 / (took + gap) as f64 * 1e6;
        let (mut at, mut tick, mut r) = (0, 0, Speed::default());
        while tick < 200 * SECOND {
            tick += 250_013;
            while at + took <= tick {
                d.track.push(Run { start: at, end: at + took, amount: tokens, bytes: 0 });
                at += took + gap;
            }
            r = d.read(tick, false);
            if tick > 3 * SECOND {
                near(r.rate.now, want);
                near(Some(r.busy_ratio), if tick < 11 * SECOND { r.busy_ratio } else { 0.999 });
            }
        }
        near(r.rate.ewma10, want);
        near(r.rate.mean60, want);
        assert_eq!(d.track.total(), at / (took + gap) * tokens);
    }

    /// A program that takes a third of a second is not on record while it runs. The rate must not dip meanwhile.
    #[test]
    fn a_program_under_way_does_not_lower_the_rate() {
        let mut d = Decoding::default();
        steady(&mut d.track, 0, 5 * SECOND, 300_000, 0, 30);
        let end = d.track.last.end;
        for late in [0, 100_000, 299_999, 449_999] {
            near(d.read(end + late, false).rate.now, 100.0);
        }
        // Overdue: something else is going on, and the rate falls.
        assert!(d.read(end + 1_450_000, false).rate.now.unwrap() < 51.0);
    }

    #[test]
    fn a_rate_counts_from_when_the_work_began() {
        let mut d = Decoding::default();
        steady(&mut d.track, 100 * SECOND, 100 * SECOND + 500_000, 20_000, 0, 2);
        let r = d.read(100 * SECOND + 500_000, false).rate;
        near(r.now, 100.0);
        near(r.mean60, 100.0);
        // Ten seconds later it has been idle: the last two seconds had nothing, the last minute still has it, from then on.
        let r = d.read(110 * SECOND, true).rate;
        assert_eq!(r.now, Some(0.0));
        near(r.mean60, 5.0);
        // Work again. Two seconds without any is a pause for `now`, but not for the minute.
        steady(&mut d.track, 111 * SECOND, 112 * SECOND, 20_000, 0, 2);
        let r = d.read(112 * SECOND, false).rate;
        near(r.now, 100.0);
        near(r.mean60, 150.0 / 12.0);
    }

    #[test]
    fn an_idle_engine_has_a_rate_of_zero_and_reads_at_no_speed() {
        let (mut d, mut p) = (Decoding::default(), Prompts::default());
        assert_eq!(d.read(5 * SECOND, true).rate, Rate { now: Some(0.0), ewma10: Some(0.0), mean60: Some(0.0) });
        assert_eq!(p.read(5 * SECOND).rate, Rate::default());
    }

    /// Passes of 1,024 rows between steps, a tenth of the time: 3,500 rows a second is the speed of reading, not 350.
    #[test]
    fn the_speed_of_reading_leaves_out_the_time_between() {
        let mut p = Prompts::default();
        let took = 292_571; // 1,024 rows at 3,500 a second
        steady(&mut p.track, 0, 100 * SECOND, took, 9 * took, 1024);
        let end = p.track.last.end;
        let r = p.read(end);
        for rate in [r.rate.now, r.rate.ewma10, r.rate.mean60] {
            near(rate, 3500.0);
        }
        assert!((r.busy_ratio - 0.1).abs() < 0.03, "{}", r.busy_ratio);
        // `ewma10` keeps its value while nothing is read, the two windows know nothing.
        let later = p.read(end + 61 * SECOND);
        assert_eq!(later.rate, Rate { now: None, ewma10: r.rate.ewma10, mean60: None });
        assert_eq!(later.busy_ratio, 0.0);
    }

    /// The window is cut through the middle of a pass that took longer than the window.
    #[test]
    fn a_pass_longer_than_the_window_counts_with_its_share() {
        let mut p = Prompts::default();
        p.track.push(Run { start: 0, end: 4 * SECOND, amount: 8192, bytes: 100 });
        let r = p.read(5 * SECOND);
        near(r.rate.now, 2048.0);
        assert_eq!((r.now.time, r.now.amount, r.now.bytes), (1e6, 2048.0, 25.0));
    }

    /// A pass over the ends of several prompts is on record once for each of them: from the same beginning, and until its rows were
    /// taken over, one prompt after the other.
    #[test]
    fn a_pass_over_several_prompts_is_one_pass() {
        let (mut whole, mut parts) = (Prompts::default(), Prompts::default());
        for i in 0..40 {
            let (start, took) = (i * 500_000, 100_000);
            whole.track.push(Run { start, end: start + took + 30, amount: 800, bytes: 80 });
            for (late, amount) in [(0, 100), (10, 500), (20, 150), (30, 50)] {
                parts.track.push(Run { start, end: start + took + late, amount, bytes: amount / 10 });
                // Whoever looks in between has no part twice.
                if i % 7 == 0 {
                    parts.read(start + took + late);
                }
            }
            let now = start + took + 1_000;
            let (want, got) = (whole.read(now), parts.read(now));
            assert_eq!((got.rate.now, got.rate.mean60, got.busy_ratio, got.now), (want.rate.now, want.rate.mean60, want.busy_ratio, want.now), "pass {i}");
        }
        assert_eq!((parts.track.total(), parts.track.written), (40 * 800, 40));
        near(parts.read(20 * SECOND).rate.mean60, 800.0 / 0.100_030);
        near(Some(parts.read(20 * SECOND).busy_ratio), 0.200_06);
    }

    /// The rest of a program may come when its beginning has left the window already.
    #[test]
    fn a_part_that_comes_late_brings_the_whole_run_back() {
        let mut d = Decoding::default();
        d.track.push(Run { start: SECOND, end: 2 * SECOND, amount: 10, bytes: 100 });
        assert_eq!(d.read(5 * SECOND, true).now, Within { span: 2e6, ..Default::default() });
        d.track.push(Run { start: SECOND, end: 4 * SECOND, amount: 20, bytes: 200 });
        // Of its three seconds the last one is within the last two.
        assert_eq!(d.read(5 * SECOND, true).now, Within { time: 1e6, amount: 10.0, bytes: 100.0, span: 2e6 });
        assert_eq!(d.track.total(), 30);
        // And it leaves again.
        assert_eq!(d.read(7 * SECOND, true).now.amount, 0.0);
        near(d.read(9 * SECOND, true).rate.mean60, 30.0 / 8.0);
    }

    /// Every window against its definition, however runs, their late parts and the looks at them follow each other.
    #[test]
    fn a_window_has_of_every_run_the_share_that_lies_within_it() {
        let mut dice = crate::testing::Dice(0x2545_F491_4F6C_DD1D);
        for _ in 0..12 {
            let (mut t, mut runs, mut until) = (Track::default(), Vec::<Run>::new(), 0);
            for _ in 0..600 {
                let (amount, bytes) = (dice.roll(50), dice.roll(1_000));
                let r = match runs.last_mut() {
                    Some(last) if dice.roll(6) == 0 => {
                        let part = Run { start: last.start, end: last.start + dice.roll(400_000), amount, bytes };
                        *last = Run { start: last.start, end: last.end.max(part.end), amount: last.amount + amount, bytes: last.bytes + bytes };
                        part
                    }
                    last => {
                        let pause = [0, 60, 20_000, 2 * SECOND, 11 * SECOND, 70 * SECOND][[0, 1, 1, 1, 1, 1, 2, 2, 3, 4, 5][dice.roll(11) as usize]];
                        let start = last.map_or(0, |last| last.end) + pause;
                        runs.push(Run { start, end: start + 1 + dice.roll(400_000), amount, bytes });
                        *runs.last().unwrap()
                    }
                };
                t.push(r);
                if dice.roll(3) > 0 {
                    continue;
                }
                until = (runs.last().unwrap().end + [0, 1_000, 500_000, 3 * SECOND][dice.roll(4) as usize]).max(until);
                for (i, length) in SPANS.into_iter().enumerate() {
                    let from = until.saturating_sub(length);
                    let began = (0..runs.len()).rev().find(|&j| j == 0 || runs[j].start >= runs[j - 1].end + length).map_or(0, |j| runs[j].start);
                    let mut want = Within { span: (until - from.max(began)).max(1) as f64, ..Default::default() };
                    for r in &runs {
                        let inside = r.end.saturating_sub(r.start.max(from)) as f64;
                        let share = inside / (r.end - r.start) as f64;
                        want.time += inside;
                        want.amount += share * r.amount as f64;
                        want.bytes += share * r.bytes as f64;
                    }
                    let got = t.within(i, until);
                    let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
                    assert!(
                        near(got.time, want.time) && near(got.amount, want.amount) && near(got.bytes, want.bytes) && got.span == want.span,
                        "{got:?} is not {want:?}: window {i} until {until}"
                    );
                }
            }
            assert_eq!((t.runs(), t.total()), (runs.len() as u64, runs.iter().map(|r| r.amount).sum()));
        }
    }

    /// More programs than the track holds: the window is what is left, and the rate is still right.
    #[test]
    fn a_full_track_shortens_the_window() {
        let mut d = Decoding::default();
        let took = 500; // 120,000 programs a minute
        let end = steady(&mut d.track, 0, 60 * SECOND, took, 0, 1);
        let r = d.read(end, false);
        near(r.rate.mean60, 2000.0);
        near(r.rate.now, 2000.0);
        assert_eq!(d.track.total(), 120_000);
        let w = d.track.within(MINUTE, end);
        assert_eq!((w.amount, w.span), (CAPACITY as f64, (CAPACITY as u64 * took) as f64));
    }
}

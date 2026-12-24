//! Whether the server still writes as it did in the beginning: its rate and its pauses, shape by shape, from period to period.
//!
//! A rate over hours says little by itself: with four streams a step takes longer than with one, and a day has both. So a period is
//! only compared with others at the same shape, which is the number of streams and of drafts. A shape counts in a period if its steps
//! took ten seconds of it or more. Steps that captured a graph are left out: each shape has one of them, in its first period.
use std::collections::{BTreeMap, VecDeque};

use crate::rates::SECOND;
use crate::schema::{Course, Stability};

/// Length of a period, and how long one is kept besides the first.
const PERIOD: u64 = 600 * SECOND;
const KEPT: u64 = 86_400 * SECOND;
/// The time its steps must have taken for a shape to count.
const LEAST: f64 = 10.0 * SECOND as f64;
/// Shapes in one frame, those with the most periods.
const SHOWN: usize = 8;

/// Columns for the pauses: 64 to every doubling from 256 µs to half a minute, so that a value is right within 1 %.
const FINE: u32 = 6;
const FROM: u32 = 8;
const COLUMNS: usize = 17 << FINE;

fn column(us: u32) -> usize {
    let us = us.max(1 << FROM);
    let octave = us.ilog2();
    let fine = us >> (octave - FINE) & ((1 << FINE) - 1);
    (((octave - FROM) << FINE | fine) as usize).min(COLUMNS - 1)
}

/// The middle of a column.
fn middle(column: usize) -> f64 {
    let (octave, fine) = (column >> FINE, column & ((1 << FINE) - 1));
    (1u64 << (octave as u32 + FROM)) as f64 * (1.0 + (fine as f64 + 0.5) / (1 << FINE) as f64)
}

/// What a shape did in a period.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Period {
    end: u64,
    /// Tokens a second, pause p50 and pause p99.
    values: [f64; 3],
}

struct Shape {
    /// The period that runs: tokens, the time of the programs, and the pauses by length.
    tokens: u64,
    time: f64,
    pauses: Box<[u32; COLUMNS]>,
    first: Option<Period>,
    /// Those of the last day, the first of all included as long as it is one of them.
    last: VecDeque<Period>,
}

impl Shape {
    fn new() -> Shape {
        Shape { tokens: 0, time: 0.0, pauses: Box::new([0; COLUMNS]), first: None, last: VecDeque::new() }
    }

    /// The smallest length that `percent` of all pauses do not exceed.
    fn pause(&self, percent: u64) -> f64 {
        let n: u64 = self.pauses.iter().map(|&n| n as u64).sum();
        let rank = (percent * n).div_ceil(100).max(1);
        let mut below = 0;
        let at = self.pauses.iter().position(|&n| {
            below += n as u64;
            below >= rank
        });
        middle(at.unwrap_or(COLUMNS - 1))
    }

    fn close(&mut self, end: u64) {
        // Without a token there is no rate that another could be held against.
        if self.time >= LEAST && self.tokens > 0 {
            let rate = self.tokens as f64 * SECOND as f64 / self.time;
            let period = Period { end, values: [rate, self.pause(50), self.pause(99)] };
            self.first.get_or_insert(period);
            self.last.push_back(period);
        }
        (self.tokens, self.time) = (0, 0.0);
        self.pauses.fill(0);
        while self.last.front().is_some_and(|p| p.end + KEPT <= end) {
            self.last.pop_front();
        }
    }

    /// The course of value `i`, from the first period to `now`.
    fn course(&self, first: &Period, now: &Period, i: usize) -> Course {
        let mut all: Vec<f64> = self.last.iter().map(|p| p.values[i]).collect();
        all.sort_unstable_by(f64::total_cmp);
        let n = all.len();
        let median = (all[(n - 1) / 2] + all[n / 2]) / 2.0;
        let (first, now) = (first.values[i], now.values[i]);
        Course { first, now, change: now / first - 1.0, spread: (all[n - 1] - all[0]) / median }
    }
}

/// The step of one stream, for the period that runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece {
    pub streams: u8,
    /// Drafts that the window had room for.
    pub k: u8,
    pub tokens: u8,
    /// Its share of the time of its program, µs.
    pub time: f64,
    /// Since the end of the stream's step before.
    pub gap: u32,
}

#[derive(Default)]
pub(crate) struct Periods {
    shapes: BTreeMap<(u8, u8), Shape>,
    /// The end of the period that runs; 0 before the first look.
    end: u64,
}

impl Periods {
    pub fn push(&mut self, p: Piece) {
        let s = self.shapes.entry((p.streams, p.k)).or_insert_with(Shape::new);
        s.tokens += p.tokens as u64;
        s.time += p.time;
        s.pauses[column(p.gap)] += 1;
    }

    /// Ends the period if it is over, and says so. Time in which nobody looked has no periods.
    pub fn second(&mut self, now: u64) -> bool {
        let over = now >= self.end;
        let ran = over && self.end > 0;
        if ran {
            self.shapes.values_mut().for_each(|s| s.close(now));
        }
        if over {
            self.end = (now / PERIOD + 1) * PERIOD;
        }
        ran
    }

    /// The shapes that ran in two periods or more, by streams and drafts. `unix_ms` says when a time was.
    pub fn show(&self, unix_ms: impl Fn(u64) -> u64) -> Vec<Stability> {
        let mut out: Vec<Stability> = (self.shapes.iter())
            .filter_map(|(&(streams, k), s)| {
                let (first, now) = (s.first.as_ref()?, s.last.back()?);
                (first.end < now.end).then(|| {
                    let [tokens_per_s, pause_p50_us, pause_p99_us] = [0, 1, 2].map(|i| s.course(first, now, i));
                    let (first_unix_ms, now_unix_ms) = (unix_ms(first.end), unix_ms(now.end));
                    Stability {
                        streams: streams as u32,
                        k: k as u32,
                        periods: s.last.len() as u32,
                        first_unix_ms,
                        now_unix_ms,
                        tokens_per_s,
                        pause_p50_us,
                        pause_p99_us,
                    }
                })
            })
            .collect();
        out.sort_by_key(|s| std::cmp::Reverse(s.periods));
        out.truncate(SHOWN);
        out.sort_by_key(|s| (s.streams, s.k));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: u64 = 60 * SECOND;

    fn near(a: f64, b: f64) -> bool {
        (a / b - 1.0).abs() < 0.01
    }

    #[test]
    fn a_column_is_right_within_one_percent() {
        for us in (8..25).flat_map(|octave| [0, 1, 37, 200].map(|more| (1u32 << octave) + more)) {
            assert!(near(middle(column(us)), us as f64), "{us}: {}", middle(column(us)));
        }
        assert_eq!((column(0), column(256), column(u32::MAX)), (0, 0, COLUMNS - 1));
        assert!((0..100_000).map(column).is_sorted());
    }

    /// Runs one shape for a period of ten minutes: 1,000 steps of `ms`, each with `tokens`; every fiftieth waits for 200 ms more.
    fn period(p: &mut Periods, now: &mut u64, [streams, k, tokens]: [u8; 3], ms: u32) {
        for i in 0..1_000 {
            let gap = ms * 1000 + if i % 50 == 0 { 200_000 } else { 0 };
            p.push(Piece { streams, k, tokens, time: ms as f64 * 1000.0 / streams as f64, gap });
        }
        *now += 10 * MINUTE;
        p.second(*now);
    }

    /// 100 tokens a second for two periods and 80 in the third: a fifth less than at first, and as far apart.
    #[test]
    fn a_shape_is_compared_with_its_own_first_period() {
        let (mut p, mut now) = (Periods::default(), 5 * SECOND);
        p.second(now);
        period(&mut p, &mut now, [1, 2, 2], 20);
        assert_eq!(p.show(|at| at), [], "one period has nothing to be compared with");
        period(&mut p, &mut now, [1, 2, 2], 20);
        // Four streams write 200 tokens a second in steps of 40 ms. That says nothing about one stream.
        period(&mut p, &mut now, [4, 0, 2], 40);
        period(&mut p, &mut now, [1, 2, 2], 25);
        let all = p.show(|at| at / SECOND);
        assert_eq!(all.len(), 1, "{all:?}");
        let s = &all[0];
        assert_eq!((s.streams, s.k, s.periods, s.first_unix_ms, s.now_unix_ms), (1, 2, 3, 605, 2_405));
        let c = s.tokens_per_s;
        assert_eq!((c.first, c.now), (100.0, 80.0));
        assert!((c.change + 0.2).abs() < 1e-9 && (c.spread - 0.2).abs() < 1e-9, "{c:?}");
        // Of 1,000 pauses the 500th is one of 20 ms, then of 25; the 990th is one of 220 and 225.
        let (c, worst) = (s.pause_p50_us, s.pause_p99_us);
        assert!(near(c.first, 20_000.0) && near(c.now, 25_000.0) && near(worst.first, 220_000.0) && near(worst.now, 225_000.0), "{s:?}");
        assert!((c.change - 0.25).abs() < 0.03 && (c.spread - 0.25).abs() < 0.03, "{c:?}");
        // The four write again, as before.
        period(&mut p, &mut now, [4, 0, 2], 40);
        let four = &p.show(|at| at)[1];
        assert_eq!((four.streams, four.periods, four.tokens_per_s), (4, 2, Course { first: 200.0, now: 200.0, change: 0.0, spread: 0.0 }));
    }

    /// The first period stays for as long as the server runs, the others for a day.
    #[test]
    fn the_first_period_is_kept_and_the_spread_is_that_of_a_day() {
        let (mut p, mut now) = (Periods::default(), 5 * SECOND);
        p.second(now);
        period(&mut p, &mut now, [1, 0, 1], 10);
        for _ in 0..150 {
            period(&mut p, &mut now, [1, 0, 1], 20);
        }
        let s = &p.show(|at| at / SECOND)[0];
        assert_eq!((s.periods, s.first_unix_ms), (144, 605));
        assert_eq!(s.tokens_per_s, Course { first: 100.0, now: 50.0, change: -0.5, spread: 0.0 });
    }

    #[test]
    fn a_few_steps_or_no_token_make_no_period() {
        let (mut p, mut now) = (Periods::default(), 5 * SECOND);
        p.second(now);
        for _ in 0..3 {
            // 9.98 s of steps, and two streams that get nothing for 20 s.
            (0..499).for_each(|_| p.push(Piece { streams: 1, k: 0, tokens: 1, time: 20_000.0, gap: 20_000 }));
            (0..1_000).for_each(|_| p.push(Piece { streams: 2, k: 0, tokens: 0, time: 20_000.0, gap: 20_000 }));
            now += 10 * MINUTE;
            p.second(now);
        }
        assert!(p.show(|at| at).is_empty());
    }
}

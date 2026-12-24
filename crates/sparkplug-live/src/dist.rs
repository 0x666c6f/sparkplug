//! Exact percentiles, and the steps of the last minute: how long, how far apart, of which shape.
use sparkplug_core::backend::{SPK_MAX_BATCH, SPK_MAX_ENTRIES};
use sparkplug_core::telemetry::{DraftSource, MTP_POSITIONS};

use crate::rates::SECOND;
use crate::schema::{Columns, Dist, Drafts, ShapeDist, StreamsDist};

/// Steps of single streams that are kept: a minute of sixteen streams is 19,200. Beyond that the window gets shorter, and says so.
const CAPACITY: usize = 1 << 15;
const WINDOW_S: u64 = 60;
/// What a shape's best median is taken over, and the steps it needs.
const BEST_S: u64 = 10;
const BEST_STEPS: usize = 64;
/// Columns of the picture of a distribution.
const COLUMNS: u32 = 48;
/// Shapes in one frame, the most frequent ones.
const SHOWN: usize = 32;

const STREAMS: usize = SPK_MAX_BATCH as usize;
const WINDOWS: usize = MTP_POSITIONS + 1;
const SOURCES: usize = DraftSource::ALL.len();
const SHAPES: usize = STREAMS * WINDOWS * SOURCES;

/// Percentiles by nearest rank: the smallest value that has at least that share of all values at or below it. Reorders `v`.
pub(crate) fn dist(v: &mut [u32], window_s: u32) -> Option<Dist> {
    let n = v.len();
    if n == 0 {
        return None;
    }
    let rank = |percent: usize| (percent * n).div_ceil(100).max(1) - 1;
    let mut done = 0; // everything before it is no larger than anything from it on
    let mut at = |i: usize| {
        let x = *v[done..].select_nth_unstable(i - done).1;
        done = i;
        x
    };
    let (p50, p95, p99, max) = (at(rank(50)), at(rank(95)), at(rank(99)), at(n - 1));
    Some(Dist { p50, p95, p99, max, n: n as u32, window_s })
}

/// The values in columns of equal width: 1, 2 or 5 times a power of ten, as narrow as 48 columns allow up to the 99th percentile.
/// The last one holds everything above.
pub(crate) fn columns(v: &[u32], p99: u32) -> Option<Columns> {
    let min = *v.iter().min()?;
    let widths = (0..=9).flat_map(|e| [1, 2, 5].map(|m| m * 10u64.pow(e)));
    let count = |w: u64| p99 as u64 / w - min as u64 / w + 1;
    let width = widths.into_iter().find(|&w| count(w) < COLUMNS as u64).unwrap_or(5_000_000_000);
    let first = min as u64 / width;
    let mut n = vec![0u32; count(width) as usize + 1];
    let last = n.len() - 1;
    for &x in v {
        n[((x as u64 / width - first) as usize).min(last)] += 1;
    }
    if n[last] == 0 {
        n.pop();
    }
    Some(Columns { from_us: (first * width) as u32, width_us: width as u32, n })
}

/// One step of one stream.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Sample {
    pub end: u64,
    /// Since the end of the stream's step before.
    pub gap: u32,
    pub took: u32,
    /// The part of it that long contexts explain. Without an index that can be most of it.
    pub keys: u32,
    pub streams: u8,
    /// Rows of the window.
    pub rows: u8,
    pub source: u8,
    pub drafted: u8,
    pub accepted: u8,
    pub emitted: u8,
}

impl Sample {
    /// The cell of its shape, as `/metrics` tells shapes apart.
    fn shape(&self) -> usize {
        let streams = (self.streams as usize).clamp(1, STREAMS) - 1;
        let k = (self.rows as usize).clamp(1, WINDOWS) - 1;
        (streams * WINDOWS + k) * SOURCES + (self.source as usize).min(SOURCES - 1)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Cell {
    n: u32,
    /// Where its values begin in the scratch, and where the next one goes.
    at: u32,
    next: u32,
    took: u64,
    keys: u64,
    emitted: u32,
    drafted: u32,
    accepted: u32,
}

impl Cell {
    fn range(&self) -> std::ops::Range<usize> {
        self.at as usize..(self.at + self.n) as usize
    }
}

/// What the minute says.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Minute {
    /// The times between tokens, added up over all streams.
    pub written_us: u64,
    pub itl: Option<Dist>,
    pub columns: Option<Columns>,
    /// By number of streams, without their fairness.
    pub by_streams: Vec<StreamsDist>,
    pub shapes: Vec<ShapeDist>,
    pub tokens_per_step: Option<f64>,
    pub streams_per_step: Option<f64>,
    /// Without the forced drafts, which are right by definition.
    pub acceptance: Option<f64>,
    /// In the order of `DraftSource::ALL`.
    pub by_source: [Drafts; SOURCES],
}

/// The median of one shape over the last ten seconds, beside the best it has had, both without the time that grows with the context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pace {
    pub streams: u32,
    pub k: u32,
    pub source: DraftSource,
    pub median: u32,
    pub best: u32,
    /// The time that grows with the context, by the model of the step: its mean over the ten seconds.
    pub keys: u32,
    /// The median of the last minute, all time included.
    pub usual: u32,
}

pub(crate) struct Steps {
    ring: Box<[Sample]>,
    written: u64,
    tail: u64,
    scratch: Vec<u32>,
    cells: Box<[Cell]>,
    best: Box<[u32]>,
    paces: Vec<Pace>,
}

impl Default for Steps {
    fn default() -> Self {
        Steps {
            ring: vec![Sample::default(); CAPACITY].into(),
            written: 0,
            tail: 0,
            scratch: Vec::with_capacity(CAPACITY),
            cells: vec![Cell::default(); SHAPES].into(),
            best: vec![0; SHAPES].into(),
            paces: Vec::with_capacity(SHOWN),
        }
    }
}

impl Steps {
    pub fn push(&mut self, s: Sample) {
        self.ring[self.written as usize % CAPACITY] = s;
        self.written += 1;
    }

    fn at(&self, i: u64) -> Sample {
        self.ring[i as usize % CAPACITY]
    }

    /// The first sample after `from`, from `first` on.
    fn after(&self, from: u64, first: u64) -> u64 {
        let first = first.max(self.written.saturating_sub(CAPACITY as u64));
        (first..self.written).find(|&i| self.at(i).end > from).unwrap_or(self.written)
    }

    /// Everything about the last minute; once a second is often enough.
    pub fn minute(&mut self, now: u64) -> Minute {
        self.paces.clear();
        self.tail = self.after(now.saturating_sub(WINDOW_S * SECOND), self.tail);
        let n = self.written - self.tail;
        if n == 0 {
            return Minute::default();
        }
        let window_s = if n < CAPACITY as u64 { WINDOW_S as u32 } else { (now.saturating_sub(self.at(self.tail).end) / SECOND).max(1) as u32 };
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        scratch.extend((self.tail..self.written).map(|i| self.at(i).gap));
        let itl = dist(&mut scratch, window_s);
        let mut out =
            Minute { written_us: scratch.iter().map(|g| *g as u64).sum(), columns: columns(&scratch, itl.map_or(0, |d| d.p99)), itl, ..Default::default() };

        out.by_streams = self.by_streams(&mut scratch, window_s);
        let (rounds, emitted) = self.by_shape(&mut scratch, self.tail, |s| s.took);
        for (i, c) in self.cells.iter().enumerate().filter(|(_, c)| c.n > 0) {
            let source = DraftSource::ALL[i % SOURCES];
            let drafts = &mut out.by_source[i % SOURCES];
            (drafts.drafted, drafts.accepted) = (drafts.drafted + c.drafted as u64, drafts.accepted + c.accepted as u64);
            out.shapes.push(ShapeDist {
                streams: (i / (WINDOWS * SOURCES) + 1) as u32,
                k: (i / SOURCES % WINDOWS) as u32,
                source: source.name().into(),
                us: dist(&mut scratch[c.range()], window_s).unwrap_or_default(),
                mean_us: (c.took / c.n as u64) as u32,
                best_p50_us: None,
                tokens_per_step: c.emitted as f64 / c.n as f64,
                acceptance: (c.drafted > 0).then(|| c.accepted as f64 / c.drafted as f64),
            });
        }
        self.pace(&mut scratch, now, &mut out.shapes);
        self.scratch = scratch;

        out.tokens_per_step = Some(emitted as f64 / n as f64);
        out.streams_per_step = Some(n as f64 / rounds);
        let (drafted, accepted) = (DraftSource::ALL.iter().zip(&out.by_source))
            .filter(|(s, _)| **s != DraftSource::Forced)
            .fold((0, 0), |(d, a), (_, x)| (d + x.drafted, a + x.accepted));
        out.acceptance = (drafted > 0).then(|| accepted as f64 / drafted as f64);
        out.shapes.sort_by_key(|s| std::cmp::Reverse(s.us.n));
        out.shapes.truncate(SHOWN);
        out
    }

    fn by_streams(&self, scratch: &mut Vec<u32>, window_s: u32) -> Vec<StreamsDist> {
        let minute = || (self.tail..self.written).map(|i| self.at(i));
        let mut tokens = [0u64; u8::MAX as usize + 1];
        minute().for_each(|s| tokens[s.streams as usize] += s.emitted as u64);
        let mut out = vec![];
        for (streams, &tokens) in tokens.iter().enumerate().filter(|(_, tokens)| **tokens > 0) {
            scratch.clear();
            scratch.extend(minute().filter(|s| s.streams as usize == streams).map(|s| s.gap));
            let tokens_per_piece = tokens as f64 / scratch.len() as f64;
            out.extend(dist(scratch, window_s).map(|us| StreamsDist { streams: streams as u32, us, tokens_per_piece, fairness: None }));
        }
        out
    }

    /// Adds up the samples from `first` on by shape, and puts a value of each into `scratch`, shape after shape. Returns how many
    /// rounds of steps they are, and the tokens.
    fn by_shape(&mut self, scratch: &mut Vec<u32>, first: u64, value: fn(&Sample) -> u32) -> (f64, u64) {
        self.cells.fill(Cell::default());
        let (mut rounds, mut emitted) = (0.0, 0);
        for i in first..self.written {
            let s = self.at(i);
            let c = &mut self.cells[s.shape()];
            c.n += 1;
            c.took += s.took as u64;
            c.keys += s.keys as u64;
            c.emitted += s.emitted as u32;
            c.drafted += s.drafted as u32;
            c.accepted += s.accepted as u32;
            rounds += 1.0 / s.streams.max(1) as f64;
            emitted += s.emitted as u64;
        }
        let mut at = 0;
        for c in self.cells.iter_mut() {
            (c.at, c.next, at) = (at, at, at + c.n);
        }
        scratch.clear();
        scratch.resize(at as usize, 0);
        for i in first..self.written {
            let s = self.at(i);
            let c = &mut self.cells[s.shape()];
            scratch[c.next as usize] = value(&s);
            c.next += 1;
        }
        (rounds, emitted)
    }

    /// Compares every shape's median of the last ten seconds with the best one so far.
    fn pace(&mut self, scratch: &mut Vec<u32>, now: u64, shapes: &mut [ShapeDist]) {
        let first = self.after(now.saturating_sub(BEST_S * SECOND), self.tail);
        self.by_shape(scratch, first, |s| s.took.saturating_sub(s.keys));
        for shape in shapes {
            let source = DraftSource::ALL.iter().position(|s| s.name() == shape.source).unwrap_or(0);
            let i = ((shape.streams as usize - 1) * WINDOWS + shape.k as usize) * SOURCES + source;
            let (c, best) = (self.cells[i], &mut self.best[i]);
            // The streams of one program share its time: that many steps say one thing.
            if c.n as usize >= BEST_STEPS * (shape.streams as usize).min(SPK_MAX_ENTRIES as usize) {
                let median = dist(&mut scratch[c.range()], BEST_S as u32).map_or(0, |d| d.p50);
                // What a long context takes is an estimate. Where that is most of the time, the rest is no measure for others.
                if 4 * c.keys <= c.took {
                    *best = if *best == 0 { median } else { median.min(*best) };
                }
                if *best > 0 {
                    let (source, keys) = (DraftSource::ALL[source], (c.keys / c.n as u64) as u32);
                    self.paces.push(Pace { streams: shape.streams, k: shape.k, source, median, best: *best, keys, usual: shape.us.p50 });
                }
            }
            shape.best_p50_us = (*best > 0).then_some(*best);
        }
    }

    /// The shapes that ran often enough in the last ten seconds to be judged, as of the last [`Steps::minute`].
    pub fn paces(&self) -> &[Pace] {
        &self.paces
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift: the same numbers every time.
    struct Dice(u64);
    impl Dice {
        fn roll(&mut self, below: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % below as u64) as u32
        }
    }

    #[test]
    fn percentiles_equal_those_of_a_sorted_copy() {
        let mut dice = Dice(7);
        for n in (1..=130).chain([999, 1000, 1001, 32_768]) {
            for below in [1, 3, 50_000, u32::MAX] {
                let mut v: Vec<u32> = (0..n).map(|_| dice.roll(below)).collect();
                let mut sorted = v.clone();
                sorted.sort_unstable();
                // The smallest value with at least that share of all at or below it.
                let want = |percent: usize| *sorted.iter().enumerate().find(|(i, _)| (i + 1) * 100 >= percent * n).unwrap().1;
                let d = dist(&mut v, 60).unwrap();
                assert_eq!((d.p50, d.p95, d.p99, d.max), (want(50), want(95), want(99), sorted[n - 1]), "{n} values below {below}");
                assert_eq!((d.n, d.window_s), (n as u32, 60));
                v.sort_unstable();
                assert_eq!(v, sorted, "nothing is lost");
            }
        }
        assert_eq!(dist(&mut [], 60), None);
    }

    #[test]
    fn columns_hold_every_value_once_and_the_last_one_the_rest() {
        let mut dice = Dice(11);
        for (n, base, spread) in [(1, 0, 1), (5, 18_000, 9_000), (12_000, 25_000, 3_000), (12_000, 100, 4_000_000), (3, u32::MAX - 9, 9)] {
            let mut v: Vec<u32> = (0..n).map(|_| base + dice.roll(spread)).collect();
            v.push(base.saturating_add(40 * (spread / 2)));
            let d = dist(&mut v, 60).unwrap();
            let c = columns(&v, d.p99).unwrap();
            assert!(c.n.len() <= 48, "{} columns", c.n.len());
            assert_eq!(c.n.iter().sum::<u32>() as usize, v.len());
            assert!(c.from_us % c.width_us == 0 && c.from_us <= *v.iter().min().unwrap());
            for (i, &n) in c.n.iter().enumerate() {
                let from = c.from_us as u64 + i as u64 * c.width_us as u64;
                let to = if i + 1 == c.n.len() { u64::MAX } else { from + c.width_us as u64 };
                assert_eq!(v.iter().filter(|&&x| (from..to).contains(&(x as u64))).count() as u32, n, "column {i} of {c:?}");
            }
        }
        // Wide enough that 48 will do, and no wider.
        let v: Vec<u32> = (18_000..30_000).step_by(10).collect();
        let c = columns(&v, 29_880).unwrap();
        assert_eq!((c.from_us, c.width_us, c.n.len()), (18_000, 500, 24));
        assert_eq!(columns(&[], 0), None);
    }

    fn sample(end: u64, took: u32, streams: u8, source: DraftSource) -> Sample {
        let drafted = if source == DraftSource::None { 0 } else { 2 };
        Sample { end, gap: took + 100, took, keys: 0, streams, rows: 3, source: source as u8, drafted, accepted: drafted / 2, emitted: 1 + drafted / 2 }
    }

    #[test]
    fn steps_are_told_apart_by_shape_and_leave_after_a_minute() {
        let mut s = Steps::default();
        for i in 0..4000u64 {
            let end = (i + 1) * 25_000;
            s.push(sample(end, 25_000 + i as u32 % 7, 2, DraftSource::Mtp));
            s.push(sample(end, 25_000 + i as u32 % 7, 2, if i % 4 == 0 { DraftSource::Forced } else { DraftSource::Mtp }));
        }
        let m = s.minute(100 * SECOND);
        assert_eq!(m.itl, Some(Dist { p50: 25_103, p95: 25_106, p99: 25_106, max: 25_106, n: 4800, window_s: 60 }));
        assert_eq!((m.tokens_per_step, m.streams_per_step), (Some(2.0), Some(2.0)));
        assert_eq!(
            m.shapes.iter().map(|s| (s.streams, s.k, s.source.as_str(), s.us.n, s.us.p50)).collect::<Vec<_>>(),
            [(2, 2, "mtp", 4200, 25_003), (2, 2, "forced", 600, 25_003)]
        );
        assert_eq!((m.by_source[1], m.by_source[3]), (Drafts { drafted: 8400, accepted: 4200 }, Drafts { drafted: 1200, accepted: 600 }));
        assert_eq!((m.acceptance, m.shapes[0].acceptance, m.shapes[0].tokens_per_step, m.shapes[0].mean_us), (Some(0.5), Some(0.5), 2.0, 25_002));
        // Half an hour later nothing of it is left but the best median.
        assert_eq!(s.minute(1900 * SECOND), Minute::default());
        assert!(s.paces().is_empty());
        s.push(sample(1901 * SECOND, 30_000, 2, DraftSource::Mtp));
        assert_eq!(s.minute(1901 * SECOND).shapes[0].best_p50_us, Some(25_003));
    }

    /// One stream with a piece of one token every 20 ms, then four with pieces of three every 50 ms, one of them once after 700 ms.
    #[test]
    fn pauses_are_told_apart_by_the_streams_that_wrote_together() {
        let mut s = Steps::default();
        let of = |streams: u8, end: u64, gap: u32, emitted: u8| Sample { gap, emitted, ..sample(end, gap, streams, DraftSource::None) };
        (1..=100).for_each(|i| s.push(of(1, i * 20_000, 20_000, 1)));
        for i in 1..=50 {
            (0..4).for_each(|r| s.push(of(4, 2 * SECOND + i * 50_000, if (i, r) == (50, 3) { 700_000 } else { 50_000 }, 3)));
        }
        let us = |p50, p95, p99, max, n| Dist { p50, p95, p99, max, n, window_s: 60 };
        let row = |streams, us, tokens_per_piece| StreamsDist { streams, us, tokens_per_piece, fairness: None };
        let want = [row(1, us(20_000, 20_000, 20_000, 20_000, 100), 1.0), row(4, us(50_000, 50_000, 50_000, 700_000, 200), 3.0)];
        assert_eq!(s.minute(5 * SECOND).by_streams, want);
        assert_eq!(s.minute(62 * SECOND + 1).by_streams, want[1..], "the first two seconds are over");
    }

    /// The best median is one of ten seconds, and has no time in it that a long context explains.
    #[test]
    fn the_best_median_of_a_shape_is_kept_without_the_time_for_the_index() {
        let mut s = Steps::default();
        let run = |s: &mut Steps, from: u64, seconds: u64, took: u32, keys: u32| {
            for i in 0..seconds * 50 {
                s.push(Sample { keys, ..sample(from * SECOND + (i + 1) * 20_000, took, 1, DraftSource::Mtp) });
            }
            s.minute((from + seconds) * SECOND);
            s.paces().to_vec()
        };
        let pace = |median, best, keys, usual| Pace { streams: 1, k: 2, source: DraftSource::Mtp, median, best, keys, usual };
        assert_eq!(run(&mut s, 0, 10, 18_000, 0), [pace(18_000, 18_000, 0, 18_000)]);
        assert_eq!(run(&mut s, 10, 20, 23_000, 5_000), [pace(18_000, 18_000, 5_000, 23_000)]);
        assert_eq!(run(&mut s, 30, 40, 20_000, 0), [pace(20_000, 18_000, 0, 20_000)]);
        assert_eq!(run(&mut s, 80, 1, 9_000, 0), [], "50 steps are too few to judge by");
    }

    #[test]
    fn a_full_ring_says_how_short_its_window_is() {
        let mut s = Steps::default();
        (0..100_000u64).for_each(|i| s.push(sample((i + 1) * 500, 400, 1, DraftSource::None)));
        let m = s.minute(50 * SECOND);
        assert_eq!(m.itl.map(|d| (d.n, d.window_s)), Some((CAPACITY as u32, 16)));
        assert_eq!(m.acceptance, None);
    }
}

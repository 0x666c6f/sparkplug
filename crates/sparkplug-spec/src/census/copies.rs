//! How often the MTP drafter is right where the text copies itself. No server says so, but one that
//! logs its acceptance every few seconds says how often it was right over so many windows, and the texts
//! it wrote meanwhile say how much of them was copied: of enough such intervals the two come apart.

/// The seconds from one line of a vLLM server about its drafts to the next.
const LOG_SECONDS: f64 = 10.0;

/// An output of a run: when its first and its last token came, in s, and which of its tokens were copied
/// from the text before them ([`copied_tokens`](crate::replay::copied_tokens)).
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    pub from: f64,
    pub to: f64,
    pub copied: Vec<bool>,
}

/// What a server says of its windows of two MTP drafts over some seconds, all its streams together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub from: f64,
    pub to: f64,
    pub windows: f64,
    /// Windows whose first draft was right, and those whose second one was right as well.
    pub right: [f64; 2],
}

impl Interval {
    /// The intervals that the log of a vLLM server tells of, those without a window left out. Its clock
    /// is in s since the month began.
    pub fn logged(log: &str) -> Vec<Interval> {
        let one = |l: &str| {
            let (when, what) = l.split_once("SpecDecoding metrics:")?;
            let when: Vec<f64> = when.split_once("INFO ")?.1.split(['-', ' ', ':']).skip(1).map_while(|n| n.parse().ok()).collect();
            let [day, h, m, s] = when[..] else { return None };
            let to = ((day * 24.0 + h) * 60.0 + m) * 60.0 + s;
            let after = |name: &str| Some(what.split_once(name)?.1);
            let windows = after("Drafted: ")?.split(' ').next()?.parse::<f64>().ok()? / 2.0;
            let rates: Vec<f64> = after("Per-position acceptance rate: ")?.split(", ").map_while(|r| r.parse().ok()).collect();
            let [first, both] = rates[..] else { return None };
            let shares = rates.iter().all(|r| (0.0..=1.0).contains(r));
            (windows > 0.0 && shares).then_some(Interval { from: to - LOG_SECONDS, to, windows, right: [first * windows, both * windows] })
        };
        log.lines().filter_map(one).collect()
    }
}

/// How often the first draft of the MTP drafter is right, and the second where the first is: at tokens
/// that the text copies, and elsewhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtCopies {
    pub elsewhere: [f64; 2],
    pub copied: [f64; 2],
    /// The standard errors of the two, from how far the intervals are off.
    pub errors: [[f64; 2]; 2],
    /// Windows, and how often the drafts were right over all of them, whatever the text did.
    pub windows: f64,
    pub overall: [f64; 2],
}

impl AtCopies {
    /// The rates that fit `intervals` best, by least squares, when `outputs` were written in windows of
    /// two drafts meanwhile. The streams that write in an interval have an equal part of its windows, and
    /// a token is copied or it is not: what else makes a text easy goes into the errors. `None` when the
    /// two rates do not come apart.
    pub fn fit(outputs: &[Output], intervals: &[Interval]) -> Option<AtCopies> {
        let writing = |o: &Output, i: &Interval| (o.to.min(i.to) - o.from.max(i.from)).max(0.0);
        let all: Vec<f64> = intervals.iter().map(|i| outputs.iter().map(|o| writing(o, i)).sum()).collect();
        // Of every output, its windows up to the end of each interval.
        let windows_of = |o: &Output| {
            let add = |sum: &mut f64, (i, all): (&Interval, &f64)| {
                *sum += if *all > 0.0 { i.windows * writing(o, i) / all } else { 0.0 };
                Some(*sum)
            };
            intervals.iter().zip(&all).scan(0.0, add).collect()
        };
        let windows: Vec<Vec<f64>> = outputs.iter().map(windows_of).collect();
        let (mut rates, mut errors) = ([[0.6; 2]; 2], [[0.0; 2]; 2]);
        // Where a text was in an interval depends a little on the rates.
        for _ in 0..8 {
            let mut checked = vec![[[0.0; 2]; 2]; intervals.len()];
            outputs.iter().zip(&windows).for_each(|(o, windows)| walk(&o.copied, windows, &rates, &mut checked));
            for d in 0..2 {
                let of = |(i, c): (&Interval, &[[f64; 2]; 2])| {
                    let (n, sum) = ([i.windows, i.right[0]][d], c[d][0] + c[d][1]);
                    (n > 0.0 && sum > 0.0).then(|| Checked { of: c[d].map(|c| c / sum * n), all: n, right: i.right[d] })
                };
                let seen: Vec<_> = intervals.iter().zip(&checked).filter_map(of).collect();
                (rates[d], errors[d]) = two_rates(&seen)?;
            }
        }
        let sum = |f: fn(&Interval) -> f64| intervals.iter().zip(&all).filter(|(_, all)| **all > 0.0).map(|(i, _)| f(i)).sum::<f64>();
        let (windows, first, both) = (sum(|i| i.windows), sum(|i| i.right[0]), sum(|i| i.right[1]));
        let turned = |m: [[f64; 2]; 2]| [[m[0][0], m[1][0]], [m[0][1], m[1][1]]];
        let [elsewhere, copied] = turned(rates);
        Some(AtCopies { elsewhere, copied, errors: turned(errors), windows, overall: [first / windows, both / first] })
    }
}

/// Adds to `checked`, for every interval, how often each draft of the windows of an output is checked, by
/// whether its token is copied, where `rates[d]` says how often draft `d` is right for each of the two.
/// `windows[i]`: how many windows the output had by the end of interval `i`.
fn walk(copied: &[bool], windows: &[f64], rates: &[[f64; 2]; 2], checked: &mut [[[f64; 2]; 2]]) {
    let of = |t: usize| copied.get(t).map_or(0, |&c| usize::from(c));
    // `visit(token, windows that start there, those of them whose first draft is right)`.
    let each = |visit: &mut dyn FnMut(usize, f64, f64)| {
        // How often a window starts at this token, and as far as is known at the next two.
        let mut starts = [1.0, 0.0, 0.0];
        for t in 0..copied.len() {
            let first = starts[0] * rates[0][of(t)];
            let both = first * rates[1][of(t + 1)];
            visit(t, starts[0], first);
            starts = [starts[1] + starts[0] - first, starts[2] + first - both, both];
        }
    };
    let mut expected = 0.0;
    each(&mut |_, starts, _| expected += starts);
    let Some(all) = windows.last().filter(|_| expected > 0.0) else { return };
    let scale = all / expected;
    let (mut had, mut i) = (0.0, 0);
    each(&mut |t, starts, first| {
        while i + 1 < windows.len() && had >= windows[i] {
            i += 1;
        }
        checked[i][0][of(t)] += starts * scale;
        checked[i][1][of(t + 1)] += first * scale;
        had += starts * scale;
    });
}

/// Drafts that were checked: those of a token that is not copied and of one that is, all of them, and
/// how many were right.
struct Checked {
    of: [f64; 2],
    all: f64,
    right: f64,
}

/// The rates of the two kinds under which as many are right as were, and their standard errors. `None`
/// when all of `seen` have the same share of each.
fn two_rates(seen: &[Checked]) -> Option<([f64; 2], [f64; 2])> {
    let sum = |f: &dyn Fn(&Checked) -> f64| seen.iter().map(|s| f(s) / s.all).sum::<f64>();
    let [aa, ab, bb] = [(0, 0), (0, 1), (1, 1)].map(|(i, j)| sum(&|s| s.of[i] * s.of[j]));
    let [ar, br] = [0, 1].map(|i| sum(&|s| s.of[i] * s.right));
    let det = aa * bb - ab * ab;
    if det <= 1e-9 * aa * bb || det.is_nan() {
        return None;
    }
    let rates = [(ar * bb - br * ab) / det, (br * aa - ar * ab) / det].map(|r| r.clamp(0.0, 1.0));
    let scatter = sum(&|s| (s.right - rates[0] * s.of[0] - rates[1] * s.of[1]).powi(2)) / seen.len().saturating_sub(2).max(1) as f64;
    Some((rates, [(bb / det * scatter).sqrt(), (aa / det * scatter).sqrt()]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    /// Texts of new tokens and copies by turns, written by four streams side by side, a window each every
    /// 25 ms, and what a server logs of it.
    fn run(elsewhere: [f64; 2], copied: [f64; 2], seed: u64) -> (Vec<Output>, Vec<Interval>) {
        let mut rng = SplitMix64(seed);
        let (mut outputs, mut free) = (vec![], [0.0f64; 4]);
        let mut intervals: Vec<Interval> = vec![];
        for text in 0..24 {
            // A text copies more or less of itself, in runs, as they do.
            let run_of = |c: bool, n: u64| std::iter::repeat_n(c, n as usize);
            let mut flags = vec![];
            while flags.len() < 9_000 {
                flags.extend(run_of(false, 1 + rng.below(400)).chain(run_of(true, 1 + rng.below(30 + 40 * (text % 7)))));
            }
            let stream = (0..4).min_by(|&a, &b| free[a].total_cmp(&free[b])).unwrap();
            let from = free[stream] + 1.0;
            let (mut now, mut t) = (from, 0);
            while t < flags.len() {
                let mut held = [false; 2];
                for d in 0..2 {
                    let rate = flags.get(t + d).map_or(0.0, |&c| if c { copied[d] } else { elsewhere[d] });
                    held[d] = (d == 0 || held[0]) && rng.unit() < rate;
                }
                let i = (now / LOG_SECONDS) as usize;
                while intervals.len() <= i {
                    let from = intervals.len() as f64 * LOG_SECONDS;
                    intervals.push(Interval { from, to: from + LOG_SECONDS, windows: 0.0, right: [0.0; 2] });
                }
                intervals[i].windows += 1.0;
                (0..2).for_each(|d| intervals[i].right[d] += f64::from(held[d]));
                t += 1 + held.iter().filter(|h| **h).count();
                now += 0.025;
            }
            outputs.push(Output { from, to: now, copied: flags });
            free[stream] = now;
        }
        intervals.retain(|i| i.windows > 0.0);
        (outputs, intervals)
    }

    #[test]
    fn the_rates_come_back_from_the_log() {
        for (seed, elsewhere, copied) in [(1, [0.63, 0.53], [0.88, 0.85]), (2, [0.65, 0.62], [0.65, 0.62]), (3, [0.5, 0.6], [0.97, 0.99])] {
            let (outputs, intervals) = run(elsewhere, copied, seed);
            let fit = AtCopies::fit(&outputs, &intervals).unwrap();
            for d in 0..2 {
                for (got, want, error) in [(fit.elsewhere[d], elsewhere[d], fit.errors[0][d]), (fit.copied[d], copied[d], fit.errors[1][d])] {
                    assert!((got - want).abs() < 3.0 * error && error < 0.04, "draft {d}: {got} ± {error}, not {want}");
                }
                let (low, high) = (elsewhere[d].min(copied[d]), elsewhere[d].max(copied[d]));
                assert!((low - 0.01..high + 0.01).contains(&fit.overall[d]), "{fit:?}");
            }
            assert_eq!(fit.windows, intervals.iter().map(|i| i.windows).sum::<f64>());
        }
    }

    #[test]
    fn what_cannot_be_told_apart_is_not() {
        let output = |copied: &[bool]| Output { from: 0.0, to: 40.0, copied: copied.to_vec() };
        let interval = |from: f64| Interval { from, to: from + 10.0, windows: 100.0, right: [60.0, 30.0] };
        let intervals: Vec<Interval> = (0..4).map(|i| interval(f64::from(i) * 10.0)).collect();
        assert_eq!(AtCopies::fit(&[output(&[false; 800])], &intervals), None);
        assert_eq!(AtCopies::fit(&[], &intervals), None);
        // Nobody wrote in the last one.
        let (outputs, mut intervals) = run([0.6, 0.6], [0.9, 0.9], 4);
        let before = AtCopies::fit(&outputs, &intervals).unwrap();
        intervals.push(interval(1e6));
        assert_eq!(AtCopies::fit(&outputs, &intervals), Some(before));
    }

    #[test]
    fn a_log_says_what_every_interval_accepted() {
        let log = "(APIServer pid=1) INFO 12-20 22:03:44 [metrics.py:136] SpecDecoding metrics: Mean acceptance length: 2.14, Accepted throughput: 2.26 tokens/s, \
                   Drafted throughput: 3.97 tokens/s, Accepted: 25 tokens, Drafted: 44 tokens, Verified: 44 tokens, Per-position acceptance rate: 0.682, 0.455, Avg Draft \
                   acceptance rate: 56.8%\n\
                   (APIServer pid=1) INFO 12-20 22:03:54 [loggers.py:1] Engine 000: Running: 4 reqs\n\
                   INFO 12-20 22:03:54 [metrics.py:136] SpecDecoding metrics: Drafted: 0 tokens, Per-position acceptance rate: 0.0, 0.0, Avg\n\
                   INFO 12-20 22:04:04 [metrics.py:136] SpecDecoding metrics: Drafted: 30 tokens, Per-position acceptance rate: 0.6, 0.4, 0.3, Avg\n\
                   INFO 12-20 22:04:14 [metrics.py:136] SpecDecoding metrics: Drafted: 30 tokens, Per-position acceptance rate: nan, nan, Avg\n\
                   INFO 12-20 22:04:24 [metrics.py:136] SpecDecoding metrics: Drafted: 30 tokens, Per-position acceptance rate: 1.6, 0.4, Avg\n";
        let to = f64::from(((20 * 24 + 22) * 60 + 3) * 60 + 44);
        // Three drafts, or none, are not what this is for, and one line with a rate that is none would spoil the fit.
        assert_eq!(Interval::logged(log), [Interval { from: to - 10.0, to, windows: 22.0, right: [0.682 * 22.0, 0.455 * 22.0] }]);
    }
}

//! Measurements of a link between two ranks: ping-pong and the double-buffered all-reduce of
//! [`crate::collective`], timed per exchange, with every value of every exchange checked.
//!
//! The functions take any [`Transport`]: the `sparkplug-tp-bench` binary runs them over TCP or
//! the RDMA data plane between two processes, and over the in-process
//! [`crate::transport::Fabric`]. Both ranks run the same [`Case`] on a fresh transport, since
//! sequence numbers start at 1.
//!
//! Samples go into a [`Histogram`], so a run needs the same memory for 100 iterations as for the
//! 10⁹ exchanges of gate G-T0.
//!
//! - **Ping-pong.** Rank 0 puts `n` values, rank 1 gets them and puts them back, rank 0 gets the
//!   echo and compares it with what it sent. A sample is half the round trip at rank 0: the
//!   one-way time of a put and its flag, as ADR-009's link model counts it.
//! - **All-reduce.** Both ranks call [`Collectives::all_reduce`] at one exchange point with
//!   values that differ in every iteration and check the sum bit for bit against `p0 + p1`. A
//!   sample is the mean of what the two ranks' calls of one iteration took: the time an exchange
//!   costs a step whose ranks post together.
//!
//! The checks run outside the timed window. They make a stale, torn or misrouted message an
//! error instead of a fast sample (gate G-T0 asks for checked exchanges).
//!
//! **Why the mean of two calls.** A rank that posts a time `d` after its peer waits `d` less for
//! the peer's values, and the peer `d` more for its own: one rank's call is the exchange less its
//! lateness, the other's the exchange plus it. A loop of calls alone takes no `d` back: a rank
//! that starts its next call when its last one ended and its check and fill are done is late by
//! the other sign in every iteration, and by whatever the untimed work of one rank took longer
//! than that of the other. Timed alone, the calls of a rank are short and long in turn, on a link
//! that did the same thing every time. The sum of the two calls has no `d` in it: it is the two
//! one-way times, as the round trip of a ping-pong is.
//!
//! That holds while the later rank still has to wait when its own `put` has returned. So the ranks
//! **meet** before every call, in a mailbox of their own: each puts the time of its call before,
//! once its check and its next fill are done, and waits for that of the other. Neither clock runs
//! while either rank does untimed work, and what is left of `d` is the flight of a message of one
//! value. The later rank still waits if the payload flies longer than that by its own `put` or
//! more; where it does not, at the smallest sizes, a sample is over the exchange by at most half
//! of that `put`.
use crate::collective::{self, Collectives};
use crate::histogram::Histogram;
use crate::transport::Transport;
use crate::TpError;
use std::time::{Duration, Instant};

/// What is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    /// Rank 0 writes, rank 1 writes the values back; a sample is half the round trip.
    PingPong,
    /// Both ranks give a partial and get the sum; a sample is the mean of their two calls.
    AllReduce,
}

/// The mailbox in which the ranks of an all-reduce meet before each call: the one after those of
/// its exchange point.
const MEETING: usize = collective::channels(1);

impl Pattern {
    pub const ALL: [Pattern; 2] = [Pattern::PingPong, Pattern::AllReduce];

    pub const fn name(self) -> &'static str {
        match self {
            Pattern::PingPong => "pingpong",
            Pattern::AllReduce => "allreduce",
        }
    }

    pub fn parse(name: &str) -> Option<Pattern> {
        Pattern::ALL.into_iter().find(|p| p.name() == name)
    }
}

/// One measurement: a pattern at one payload size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Case {
    pub pattern: Pattern,
    /// FP32 values per message.
    pub values: usize,
    /// Iterations run before the measured ones.
    pub warmup: usize,
    /// Measured iterations.
    pub iters: usize,
}

impl Case {
    pub const fn bytes(&self) -> usize {
        self.values.saturating_mul(4)
    }

    /// Mailboxes per direction the case needs: one for ping-pong; for the all-reduce one
    /// double-buffered exchange point and the mailbox in which the ranks meet.
    pub const fn channels(&self) -> usize {
        match self.pattern {
            Pattern::PingPong => 1,
            Pattern::AllReduce => MEETING + 1,
        }
    }

    /// What both ranks must agree on, as text (the benchmark hashes it into the hello's digest).
    pub fn describe(&self) -> String {
        format!("{} {} values, {} warm-up and {} measured iterations", self.pattern.name(), self.values, self.warmup, self.iters)
    }
}

/// The default number of measured iterations for a payload: 20,000 up to 64 KiB, then about
/// 2 GB of payload per case, at least 200.
pub fn default_iters(bytes: usize) -> usize {
    if bytes <= 64 * 1024 {
        20_000
    } else {
        (2_000_000_000 / bytes.max(1)).clamp(200, 20_000)
    }
}

/// Order statistics of a run's samples, in nanoseconds. The percentiles are those of
/// [`Histogram::percentile`]: at most 0.39% above the exact ones, never below.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    pub samples: u64,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub p999: f64,
    pub max: f64,
    pub mean: f64,
}

impl Summary {
    /// `None` without samples.
    pub fn of(h: &Histogram) -> Option<Summary> {
        let percentile = |q: f64| h.percentile(q).map(|ns| ns as f64);
        Some(Summary {
            samples: h.count(),
            min: h.min()? as f64,
            p50: percentile(0.5)?,
            p90: percentile(0.9)?,
            p99: percentile(0.99)?,
            p999: percentile(0.999)?,
            max: h.max()? as f64,
            mean: h.mean()?,
        })
    }

    /// Payload rate at the median sample, in Gb/s: `bytes` per `p50`, one direction. A median that the
    /// clock cannot tell from 0 counts as the nanosecond it reads in, so the rate is always a number.
    pub fn gbit_s(&self, bytes: usize) -> f64 {
        bytes as f64 * 8.0 / self.p50.max(1.0)
    }
}

/// The values rank `rank` sends in iteration `i`, multiples of 2⁻²³ in [−1, 1). The two lowest
/// bits count the iterations, so every value differs from the one at its place in each of the
/// three iterations before: a stale message cannot pass for the right one, nor hide in a sum,
/// which is exact.
pub fn fill(rank: usize, i: u64, out: &mut [f32]) {
    let seed = (i as u32).wrapping_mul(2_654_435_761) ^ (rank as u32).wrapping_mul(0x9E37_79B9);
    for (j, v) in out.iter_mut().enumerate() {
        let x = seed ^ (j as u32).wrapping_mul(40_503);
        let x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
        *v = ((x >> 8) & !3 | i as u32 & 3) as f32 / 8_388_608.0 - 1.0;
    }
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Runs `case` on this rank of a world of two and returns its samples in nanoseconds: rank 0's
/// one-way times for ping-pong (rank 1, which only echoes, returns none); for the all-reduce the
/// mean of the two ranks' calls, on either rank. A failed check is a [`TpError::Protocol`] and
/// ends the run, as are more iterations than can be counted.
pub fn run(t: &dyn Transport, case: &Case, timeout: Duration) -> Result<Histogram, TpError> {
    if t.world() != 2 {
        return Err(TpError::Unavailable(format!("the benchmark needs two ranks, not {}", t.world())));
    }
    let Some(iterations) = case.warmup.checked_add(case.iters) else {
        return Err(TpError::Protocol(format!("{} warm-up and {} measured iterations are more than can be counted", case.warmup, case.iters)));
    };
    match case.pattern {
        Pattern::PingPong => ping_pong(t, case, iterations as u64, timeout),
        Pattern::AllReduce => all_reduce(t, case, iterations as u64, timeout),
    }
}

/// What is wrong with `got`, which should hold the values rank 0 sent in iteration `i`, in the
/// words of gate G-T0: a stale read returns the message before, a torn one a mix of two.
fn wrong_echo(got: &[f32], i: u64) -> String {
    let same_as = |i: u64| {
        let mut sent = vec![0f32; got.len()];
        fill(0, i, &mut sent);
        got.iter().zip(&sent).filter(|(a, b)| a.to_bits() == b.to_bits()).count()
    };
    let (right, old) = (same_as(i), if i > 0 { same_as(i - 1) } else { 0 });
    let kind = match got.len() - right {
        wrong if wrong == old && right == 0 => "a stale read",
        wrong if wrong == old => "a torn read",
        _ => "corrupted",
    };
    format!("the echo of iteration {i} differs from what was sent: {kind}, {right} of {} values are right and {old} are of the iteration before", got.len())
}

fn ping_pong(t: &dyn Transport, case: &Case, iterations: u64, timeout: Duration) -> Result<Histogram, TpError> {
    let (mut sent, mut got) = (vec![0f32; case.values], vec![0f32; case.values]);
    let mut samples = Histogram::new();
    for i in 0..iterations {
        let seq = i + 1;
        if t.rank() == 0 {
            fill(0, i, &mut sent);
            let start = Instant::now();
            t.put(1, 0, seq, &sent)?;
            t.get(1, 0, seq, &mut got, timeout)?;
            let round_trip = start.elapsed();
            if got.iter().zip(&sent).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(TpError::Protocol(wrong_echo(&got, i)));
            }
            if i >= case.warmup as u64 {
                samples.record(nanos(round_trip) / 2);
            }
        } else {
            t.get(0, 0, seq, &mut got, timeout)?;
            t.put(0, 0, seq, &got)?;
        }
    }
    Ok(samples)
}

fn all_reduce(t: &dyn Transport, case: &Case, iterations: u64, timeout: Duration) -> Result<Histogram, TpError> {
    let (rank, peer) = (t.rank(), 1 - t.rank());
    if case.values == 0 {
        // Every mailbox of a case has the size of its messages, the one of the meeting too.
        return Err(TpError::Protocol("an all-reduce of 0 values: the ranks tell each other their times in a mailbox of the size of the case".into()));
    }
    let mut c = Collectives::new(t, &[case.values])?;
    let (mut mine, mut theirs, mut out) = (vec![0f32; case.values], vec![0f32; case.values], vec![0f32; case.values]);
    let mut samples = Histogram::new();
    // What the call before took on this rank, in nanoseconds.
    let mut took = 0u64;
    // One meeting more than there are calls: the last one brings the peer's time of the last call.
    for i in 0..=iterations {
        if i < iterations {
            fill(rank, i, &mut mine);
        }
        // As a value, since values are what a mailbox holds. 24 bits of a time are 6 parts in 10⁸
        // of it, and a bucket of the histogram is 0.39 % wide.
        let mut word = [0f32];
        t.put(peer, MEETING, i + 1, &[took as f32])?;
        t.get(peer, MEETING, i + 1, &mut word, timeout)?;
        if i > 0 {
            if !(word[0] >= 0.0 && word[0].is_finite()) {
                return Err(TpError::Protocol(format!("rank {peer} says that its call of iteration {} took {} ns", i - 1, word[0])));
            }
            if i > case.warmup as u64 {
                samples.record(took.saturating_add(word[0] as u64) / 2);
            }
        }
        if i == iterations {
            break;
        }
        let start = Instant::now();
        c.all_reduce(0, &mine, &mut out, timeout)?;
        took = nanos(start.elapsed());
        fill(peer, i, &mut theirs);
        let (p0, p1) = if rank == 0 { (&mine, &theirs) } else { (&theirs, &mine) };
        if let Some(j) = out.iter().zip(p0.iter().zip(p1.iter())).position(|(o, (a, b))| o.to_bits() != (a + b).to_bits()) {
            return Err(TpError::Protocol(format!("iteration {i}: value {j} of the sum is {}, p0 + p1 is {}", out[j], p0[j] + p1[j])));
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{Fabric, Link};

    #[test]
    fn a_summary_is_the_statistics_of_the_histogram() {
        let mut h = Histogram::new();
        assert_eq!(Summary::of(&h), None);
        (1..=1000).rev().for_each(|ns| h.record(ns));
        let s = Summary::of(&h).unwrap();
        // Up to 511 ns the percentiles are exact; from 512 on a bucket holds two values.
        assert_eq!((s.samples, s.min, s.p50, s.p90, s.p99, s.p999, s.max, s.mean), (1000, 1.0, 500.0, 901.0, 991.0, 999.0, 1000.0, 500.5));
        // 36,864 bytes in 3,009.306 ns is the 98 Gb/s rail of ADR-009.
        let rail = Summary { p50: 3_009.306, ..s };
        assert!((rail.gbit_s(36_864) - 98.0).abs() < 1e-3);
    }

    /// What the binary prints as JSON, where no infinity has a place.
    #[test]
    fn a_median_of_0_ns_has_a_rate_that_is_a_number() {
        let mut h = Histogram::new();
        h.record(0);
        let s = Summary::of(&h).unwrap();
        assert_eq!((s.p50, s.gbit_s(36_864), s.gbit_s(0)), (0.0, 294_912.0, 0.0));
    }

    /// The sum of the two would start again at 0: a run without a sample, and without an error.
    #[test]
    fn more_iterations_than_can_be_counted_are_refused_on_either_rank() {
        for pattern in Pattern::ALL {
            let case = Case { pattern, values: 1, warmup: 100_000, iters: usize::MAX };
            let fabric = Fabric::new(2, case.channels(), case.values, Link { latency: Duration::ZERO });
            for rank in 0..2 {
                assert!(matches!(run(&fabric.endpoint(rank), &case, Duration::ZERO), Err(TpError::Protocol(why)) if why.contains("than can be counted")));
            }
            assert_eq!(fabric.puts(), 0, "{pattern:?}: refused before the first message");
        }
        assert_eq!(Case { pattern: Pattern::PingPong, values: usize::MAX, warmup: 0, iters: 1 }.bytes(), usize::MAX);
    }

    #[test]
    fn the_values_change_every_iteration_and_between_ranks() {
        let (mut a, mut b, mut c) = ([0f32; 64], [0f32; 64], [0f32; 64]);
        fill(0, 5, &mut a);
        fill(0, 6, &mut b);
        fill(1, 5, &mut c);
        assert!(a.iter().zip(&b).all(|(x, y)| x != y) && a.iter().zip(&c).all(|(x, y)| x != y));
        for (i, back) in (3..50_000).zip([1, 2, 3].into_iter().cycle()) {
            fill(1, i, &mut a[..1]);
            fill(1, i - back, &mut b[..1]);
            assert_ne!(a[0], b[0], "iteration {i} against {back} before it");
        }
        assert!(a.iter().all(|v| (-1.0..1.0).contains(v)));
        assert_eq!(default_iters(36_864), 20_000);
        assert_eq!(default_iters(4 << 20), 476);
        assert_eq!(default_iters(1 << 30), 200);
    }

    #[test]
    fn both_patterns_run_on_the_mock_fabric() {
        for pattern in Pattern::ALL {
            let case = Case { pattern, values: 300, warmup: 5, iters: 50 };
            let fabric = Fabric::new(2, case.channels(), case.values, Link { latency: Duration::ZERO });
            let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
            let (zero, one) = std::thread::scope(|scope| {
                let one = scope.spawn(|| run(&b, &case, Duration::from_secs(30)).unwrap());
                (run(&a, &case, Duration::from_secs(30)).unwrap(), one.join().unwrap())
            });
            assert_eq!(zero.count(), 50, "{pattern:?}");
            assert_eq!(one.count(), if pattern == Pattern::PingPong { 0 } else { 50 });
            // The ranks of an all-reduce meet before each of the 55 calls and once after the last.
            assert_eq!(fabric.puts(), if pattern == Pattern::PingPong { 2 * 55 } else { 2 * 55 + 2 * 56 }, "{pattern:?}");
            assert_eq!(Pattern::parse(pattern.name()), Some(pattern));
        }
        assert!(matches!(
            run(&crate::transport::Loopback, &Case { pattern: Pattern::PingPong, values: 1, warmup: 0, iters: 1 }, Duration::ZERO),
            Err(TpError::Unavailable(_))
        ));
    }

    /// A link on which a message takes 20 ms, and a rank 1 that is 10 ms behind rank 0. No exchange over this
    /// link takes less than the 20 ms. A rank that timed its own call alone had the lead of the other in it,
    /// which is whatever the other did untimed, its fill and its check: 10 ms and 30 ms in turn.
    #[test]
    fn an_all_reduce_sample_is_the_exchange_whichever_rank_is_behind() {
        let latency = Duration::from_millis(20);
        let case = Case { pattern: Pattern::AllReduce, values: 4, warmup: 0, iters: 6 };
        let fabric = Fabric::new(2, case.channels(), case.values, Link { latency });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let ranks = std::thread::scope(|scope| {
            let one = scope.spawn(|| {
                std::thread::sleep(latency / 2);
                run(&b, &case, Duration::from_secs(30)).unwrap()
            });
            [run(&a, &case, Duration::from_secs(30)).unwrap(), one.join().unwrap()]
        });
        let ms = |ns: Option<u64>| ns.unwrap() as f64 / 1e6;
        for (rank, samples) in ranks.iter().enumerate() {
            let (min, max) = (ms(samples.min()), ms(samples.max()));
            assert_eq!(samples.count(), 6, "rank {rank}");
            assert!(min >= 19.98, "rank {rank}: an exchange of {min:.3} ms over a link of 20 ms; the longest took {max:.3} ms");
        }
    }

    /// Rank 1 echoes iteration 0 honestly and iteration 1 through `fault`, which sees the message
    /// before and may change the one it is about to send back.
    fn echo_with(fault: fn(before: &[f32], echo: &mut [f32])) -> String {
        let case = Case { pattern: Pattern::PingPong, values: 4, warmup: 0, iters: 3 };
        let fabric = Fabric::new(2, 1, 4, Link { latency: Duration::ZERO });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let (mut before, mut got) = ([0f32; 4], [0f32; 4]);
                b.get(0, 0, 1, &mut before, Duration::from_secs(30)).unwrap();
                b.put(0, 0, 1, &before).unwrap();
                b.get(0, 0, 2, &mut got, Duration::from_secs(30)).unwrap();
                fault(&before, &mut got);
                b.put(0, 0, 2, &got).unwrap();
            });
            match run(&a, &case, Duration::from_secs(30)) {
                Err(TpError::Protocol(why)) => why,
                other => panic!("a wrong echo gave {other:?}"),
            }
        })
    }

    #[test]
    fn a_wrong_echo_is_an_error_that_names_the_kind_of_fault() {
        let stale = echo_with(|before, echo| echo.copy_from_slice(before));
        assert!(stale.contains("echo of iteration 1") && stale.contains("a stale read, 0 of 4 values are right and 4"), "{stale}");
        let torn = echo_with(|before, echo| echo[1..].copy_from_slice(&before[1..]));
        assert!(torn.contains("a torn read, 1 of 4 values are right and 3"), "{torn}");
        let corrupted = echo_with(|_, echo| echo[2] += 1.0);
        assert!(corrupted.contains("corrupted, 3 of 4 values are right and 0"), "{corrupted}");
    }
}

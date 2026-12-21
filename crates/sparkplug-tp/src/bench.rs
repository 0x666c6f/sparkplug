//! Measurements of a link between two ranks: ping-pong and the double-buffered all-reduce of
//! [`crate::collective`], timed per exchange, with every value of every exchange checked.
//!
//! The functions take any [`Transport`]: the `sparkplug-tp-bench` binary runs them over TCP
//! between two processes and over the in-process [`crate::transport::Fabric`], and the RDMA data
//! plane, once it exists, is measured by the same code. Both ranks run the same [`Case`] on a
//! fresh transport, since sequence numbers start at 1.
//!
//! - **Ping-pong.** Rank 0 puts `n` values, rank 1 gets them and puts them back, rank 0 gets the
//!   echo and compares it with what it sent. A sample is half the round trip at rank 0: the
//!   one-way time of a put and its flag, as ADR-009's link model counts it.
//! - **All-reduce.** Both ranks call [`Collectives::all_reduce`] at one exchange point with
//!   values that differ in every iteration and check the sum bit for bit against `p0 + p1`. A
//!   sample is one call on this rank, wait for the peer included: the time an exchange costs a
//!   step.
//!
//! The checks run outside the timed window. They make a stale, torn or misrouted message an
//! error instead of a fast sample (gate G-T0 asks for checked exchanges).
use crate::collective::{self, Collectives};
use crate::transport::Transport;
use crate::TpError;
use std::time::{Duration, Instant};

/// What is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    /// Rank 0 writes, rank 1 writes the values back; a sample is half the round trip.
    PingPong,
    /// Both ranks give a partial and get the sum; a sample is one call.
    AllReduce,
}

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
        4 * self.values
    }

    /// Mailboxes per direction the case needs: one for ping-pong, one double-buffered exchange
    /// point for the all-reduce.
    pub const fn channels(&self) -> usize {
        match self.pattern {
            Pattern::PingPong => 1,
            Pattern::AllReduce => collective::channels(1),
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

/// Order statistics of a run's samples, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    pub samples: usize,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub p999: f64,
    pub max: f64,
    pub mean: f64,
}

impl Summary {
    /// Nearest-rank percentiles of `ns`; `None` without samples.
    pub fn of(ns: &[u64]) -> Option<Summary> {
        if ns.is_empty() {
            return None;
        }
        let mut sorted = ns.to_vec();
        sorted.sort_unstable();
        let rank = |q: f64| sorted[((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1] as f64;
        Some(Summary {
            samples: sorted.len(),
            min: sorted[0] as f64,
            p50: rank(0.5),
            p90: rank(0.9),
            p99: rank(0.99),
            p999: rank(0.999),
            max: sorted[sorted.len() - 1] as f64,
            mean: sorted.iter().map(|&x| x as f64).sum::<f64>() / sorted.len() as f64,
        })
    }

    /// Payload rate at the median sample, in Gb/s: `bytes` per `p50`, one direction.
    pub fn gbit_s(&self, bytes: usize) -> f64 {
        bytes as f64 * 8.0 / self.p50
    }
}

/// The values rank `rank` sends in iteration `i`: every bit pattern changes from one iteration
/// to the next and differs between the ranks, values in [−1, 1).
pub fn fill(rank: usize, i: u64, out: &mut [f32]) {
    let seed = (i as u32).wrapping_mul(2_654_435_761) ^ (rank as u32).wrapping_mul(0x9E37_79B9);
    for (j, v) in out.iter_mut().enumerate() {
        let x = seed ^ (j as u32).wrapping_mul(40_503);
        let x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
        *v = (x >> 8) as f32 / 8_388_608.0 - 1.0;
    }
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Runs `case` on this rank of a world of two and returns its samples in nanoseconds: rank 0's
/// one-way times for ping-pong (rank 1, which only echoes, returns none), each rank's own calls
/// for the all-reduce. A failed check is a [`TpError::Protocol`].
pub fn run(t: &dyn Transport, case: &Case, timeout: Duration) -> Result<Vec<u64>, TpError> {
    if t.world() != 2 {
        return Err(TpError::Unavailable(format!("the benchmark needs two ranks, not {}", t.world())));
    }
    match case.pattern {
        Pattern::PingPong => ping_pong(t, case, timeout),
        Pattern::AllReduce => all_reduce(t, case, timeout),
    }
}

fn ping_pong(t: &dyn Transport, case: &Case, timeout: Duration) -> Result<Vec<u64>, TpError> {
    let (mut sent, mut got) = (vec![0f32; case.values], vec![0f32; case.values]);
    let mut samples = Vec::with_capacity(if t.rank() == 0 { case.iters } else { 0 });
    for i in 0..(case.warmup + case.iters) as u64 {
        let seq = i + 1;
        if t.rank() == 0 {
            fill(0, i, &mut sent);
            let start = Instant::now();
            t.put(1, 0, seq, &sent)?;
            t.get(1, 0, seq, &mut got, timeout)?;
            let round_trip = start.elapsed();
            if got.iter().zip(&sent).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(TpError::Protocol(format!("the echo of iteration {i} differs from what was sent")));
            }
            if i >= case.warmup as u64 {
                samples.push(nanos(round_trip) / 2);
            }
        } else {
            t.get(0, 0, seq, &mut got, timeout)?;
            t.put(0, 0, seq, &got)?;
        }
    }
    Ok(samples)
}

fn all_reduce(t: &dyn Transport, case: &Case, timeout: Duration) -> Result<Vec<u64>, TpError> {
    let rank = t.rank();
    let mut c = Collectives::new(t, &[case.values])?;
    let (mut mine, mut theirs, mut out) = (vec![0f32; case.values], vec![0f32; case.values], vec![0f32; case.values]);
    let mut samples = Vec::with_capacity(case.iters);
    for i in 0..(case.warmup + case.iters) as u64 {
        fill(rank, i, &mut mine);
        let start = Instant::now();
        c.all_reduce(0, &mine, &mut out, timeout)?;
        let took = start.elapsed();
        fill(1 - rank, i, &mut theirs);
        let (p0, p1) = if rank == 0 { (&mine, &theirs) } else { (&theirs, &mine) };
        if let Some(j) = out.iter().zip(p0.iter().zip(p1.iter())).position(|(o, (a, b))| o.to_bits() != (a + b).to_bits()) {
            return Err(TpError::Protocol(format!("iteration {i}: value {j} of the sum is {}, p0 + p1 is {}", out[j], p0[j] + p1[j])));
        }
        if i >= case.warmup as u64 {
            samples.push(nanos(took));
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{Fabric, Link};

    #[test]
    fn percentiles_are_nearest_rank() {
        let ns: Vec<u64> = (1..=1000).rev().collect();
        let s = Summary::of(&ns).unwrap();
        assert_eq!((s.samples, s.min, s.p50, s.p90, s.p99, s.p999, s.max, s.mean), (1000, 1.0, 500.0, 900.0, 990.0, 999.0, 1000.0, 500.5));
        let one = Summary::of(&[7]).unwrap();
        assert_eq!((one.p50, one.p999), (7.0, 7.0));
        assert_eq!(Summary::of(&[]), None);
        // 36,864 bytes in 3,009.306 ns is the 98 Gb/s rail of ADR-009.
        let rail = Summary { p50: 3_009.306, ..one };
        assert!((rail.gbit_s(36_864) - 98.0).abs() < 1e-3);
    }

    #[test]
    fn the_values_change_every_iteration_and_between_ranks() {
        let (mut a, mut b, mut c) = ([0f32; 64], [0f32; 64], [0f32; 64]);
        fill(0, 5, &mut a);
        fill(0, 6, &mut b);
        fill(1, 5, &mut c);
        assert!(a.iter().zip(&b).all(|(x, y)| x != y) && a.iter().zip(&c).all(|(x, y)| x != y));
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
            assert_eq!(zero.len(), 50, "{pattern:?}");
            assert_eq!(one.len(), if pattern == Pattern::PingPong { 0 } else { 50 });
            assert_eq!(fabric.puts(), 2 * 55);
            assert_eq!(Pattern::parse(pattern.name()), Some(pattern));
        }
        assert!(matches!(
            run(&crate::transport::Loopback, &Case { pattern: Pattern::PingPong, values: 1, warmup: 0, iters: 1 }, Duration::ZERO),
            Err(TpError::Unavailable(_))
        ));
    }

    #[test]
    fn a_wrong_echo_is_an_error_not_a_sample() {
        let case = Case { pattern: Pattern::PingPong, values: 4, warmup: 0, iters: 3 };
        let fabric = Fabric::new(2, 1, 4, Link { latency: Duration::ZERO });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut got = [0f32; 4];
                b.get(0, 0, 1, &mut got, Duration::from_secs(30)).unwrap();
                got[2] += 1.0;
                b.put(0, 0, 1, &got).unwrap();
            });
            assert!(matches!(run(&a, &case, Duration::from_secs(30)), Err(TpError::Protocol(why)) if why.contains("echo of iteration 0")));
        });
    }
}

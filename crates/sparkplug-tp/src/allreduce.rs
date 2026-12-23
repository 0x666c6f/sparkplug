//! All-reduce (sum) of a partial result over the ranks (ADR-009 "Exchange protocol").
//!
//! Both algorithms add the partials in rank order, `((p0 + p1) + p2) + …`, in FP32, so every
//! rank ends with the same bits and the two algorithms agree bit for bit. They differ in depth:
//! one-shot is one round of concurrent writes, the ring is `2 · (world − 1)` writes in sequence.
//!
//! **Reuse rule.** A mailbox holds one message and has no acknowledgement. One-shot is safe
//! because the ranks move in lock-step: a rank cannot return to an exchange point before its
//! peers have consumed what it left there, *provided another exchange point lies in between* —
//! it cannot pass that one without their partials, and they send those only after consuming the
//! earlier one. A loop over a single one-shot exchange point breaks the rule: the faster rank
//! overwrites a partial the slower one has not read. The decode step has 111 exchange points;
//! the fabric reports a broken rule as [`TpError::Protocol`] instead of adding the wrong bits.
use crate::transport::Transport;
use crate::TpError;
use std::time::Duration;

/// How the partials travel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// Every rank writes its partial to every peer; every rank adds. One round. The decode-step choice.
    OneShot,
    /// The running sum travels rank 0 → 1 → … → last, then the total travels last → 0 → 1 → ….
    Ring,
}

impl Algorithm {
    /// Writes that depend on each other: the latency of one all-reduce in units of one write.
    pub const fn depth(self, world: usize) -> usize {
        match self {
            _ if world <= 1 => 0,
            Algorithm::OneShot => 1,
            Algorithm::Ring => 2 * (world - 1),
        }
    }

    /// Writes in total.
    pub const fn writes(self, world: usize) -> usize {
        match self {
            _ if world <= 1 => 0,
            Algorithm::OneShot => world * (world - 1),
            Algorithm::Ring => 2 * (world - 1),
        }
    }
}

/// Mailboxes one exchange point uses: one for partials or the running sum, one for the ring's total.
pub const CHANNELS_PER_POINT: usize = 2;

/// Sums `partial` over all ranks into `out`. `point` names the exchange point (its mailboxes),
/// `seq` this use of it. In a world of one, `out` is `partial`.
pub fn all_reduce(t: &dyn Transport, algorithm: Algorithm, point: usize, seq: u64, partial: &[f32], out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
    if partial.len() != out.len() {
        return Err(TpError::Protocol(format!("partial of {} values, output of {}", partial.len(), out.len())));
    }
    let (rank, world) = (t.rank(), t.world());
    if world == 1 {
        out.copy_from_slice(partial);
        return Ok(());
    }
    // Of a number too large there would be the mailboxes of another point.
    let sum_channel = point.checked_mul(CHANNELS_PER_POINT).ok_or_else(|| TpError::Protocol(format!("no exchange point has the number {point}")))?;
    let total_channel = sum_channel + 1;
    match algorithm {
        Algorithm::OneShot => {
            for peer in (0..world).filter(|&p| p != rank) {
                t.put(peer, sum_channel, seq, partial)?;
            }
            let mut theirs = vec![0f32; partial.len()];
            for src in 0..world {
                let term: &[f32] = if src == rank {
                    partial
                } else {
                    t.get(src, sum_channel, seq, &mut theirs, timeout)?;
                    &theirs
                };
                if src == 0 {
                    out.copy_from_slice(term);
                } else {
                    out.iter_mut().zip(term.iter()).for_each(|(o, &v)| *o += v);
                }
            }
        }
        Algorithm::Ring => {
            let last = world - 1;
            if rank == 0 {
                out.copy_from_slice(partial);
            } else {
                t.get(rank - 1, sum_channel, seq, out, timeout)?;
                out.iter_mut().zip(partial.iter()).for_each(|(o, &v)| *o += v);
            }
            if rank < last {
                t.put(rank + 1, sum_channel, seq, out)?;
                t.get(if rank == 0 { last } else { rank - 1 }, total_channel, seq, out, timeout)?;
            }
            // The total moves on: last → 0 → 1 → … → last − 1.
            let next = if rank == last { 0 } else { rank + 1 };
            if next != last {
                t.put(next, total_channel, seq, out)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{Fabric, Link, Loopback};
    use std::time::Instant;

    const WAIT: Duration = Duration::from_secs(20);

    fn partial(rank: usize, round: u64, n: usize) -> Vec<f32> {
        // Values of very different magnitude, so the order of the additions shows in the bits.
        (0..n).map(|i| ((rank * 7919 + i * 104_729 + round as usize * 31) % 1000) as f32 * 10f32.powi(rank as i32 * 3 - 4) + 1e-3 * i as f32).collect()
    }

    fn reference(world: usize, round: u64, n: usize) -> Vec<f32> {
        let mut sum = partial(0, round, n);
        for rank in 1..world {
            sum.iter_mut().zip(partial(rank, round, n)).for_each(|(s, v)| *s += v);
        }
        sum
    }

    fn run(world: usize, algorithm: Algorithm, rounds: u64, n: usize, link: Link) -> (Vec<Vec<Vec<f32>>>, u64) {
        // Two exchange points used in turn: the reuse rule of the module documentation.
        let fabric = Fabric::new(world, 2 * CHANNELS_PER_POINT, n, link);
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..world)
                .map(|rank| {
                    let endpoint = fabric.endpoint(rank);
                    scope.spawn(move || {
                        (1..=rounds)
                            .map(|round| {
                                let mut out = vec![0f32; n];
                                all_reduce(&endpoint, algorithm, (round % 2) as usize, round, &partial(rank, round, n), &mut out, WAIT).unwrap();
                                out
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        (results, fabric.puts())
    }

    #[test]
    fn every_rank_gets_the_same_bits_and_both_algorithms_agree() {
        let no_delay = Link { latency: Duration::ZERO };
        for world in [2usize, 3, 4, 8] {
            for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
                let (results, puts) = run(world, algorithm, 50, 96, no_delay);
                for round in 1..=50u64 {
                    let want: Vec<u32> = reference(world, round, 96).iter().map(|v| v.to_bits()).collect();
                    for (rank, per_rank) in results.iter().enumerate() {
                        let got: Vec<u32> = per_rank[round as usize - 1].iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "world {world}, {algorithm:?}, rank {rank}, round {round}");
                    }
                }
                assert_eq!(puts, 50 * algorithm.writes(world) as u64, "world {world}, {algorithm:?}");
            }
        }
    }

    #[test]
    fn depth_and_writes_of_the_two_algorithms() {
        assert_eq!((Algorithm::OneShot.depth(2), Algorithm::OneShot.writes(2)), (1, 2));
        assert_eq!((Algorithm::Ring.depth(2), Algorithm::Ring.writes(2)), (2, 2));
        assert_eq!((Algorithm::OneShot.depth(8), Algorithm::OneShot.writes(8)), (1, 56));
        assert_eq!((Algorithm::Ring.depth(8), Algorithm::Ring.writes(8)), (14, 14));
        assert_eq!((Algorithm::Ring.depth(1), Algorithm::OneShot.writes(1)), (0, 0));
    }

    #[test]
    fn latency_is_paid_once_by_one_shot_and_per_hop_by_the_ring() {
        let link = Link { latency: Duration::from_millis(25) };
        for (algorithm, hops) in [(Algorithm::OneShot, 1u32), (Algorithm::Ring, 2)] {
            let start = Instant::now();
            run(2, algorithm, 4, 8, link);
            // A lower bound only: a loaded machine may be slower, never faster.
            assert!(start.elapsed() >= 4 * hops * link.latency, "{algorithm:?}: {:?}", start.elapsed());
        }
    }

    #[test]
    fn a_reused_one_shot_mailbox_is_reported_not_summed() {
        let fabric = Fabric::new(2, CHANNELS_PER_POINT, 2, Link { latency: Duration::ZERO });
        let (slow, fast) = (fabric.endpoint(0), fabric.endpoint(1));
        // Round 1: the slow rank has written its partial and is held up before it reads.
        slow.put(1, 0, 1, &[1.0, 1.0]).unwrap();
        let mut out = [0f32; 2];
        all_reduce(&fast, Algorithm::OneShot, 0, 1, &[10.0, 10.0], &mut out, WAIT).unwrap();
        assert_eq!(out, [11.0, 11.0]);
        // The fast rank is back at the same exchange point and overwrites its round-1 partial.
        fast.put(0, 0, 2, &[20.0, 20.0]).unwrap();
        // The slow rank resumes its round 1: the fabric tells it, it does not add round 2's bits.
        let late = slow.get(1, 0, 1, &mut out, Duration::from_millis(50));
        assert!(matches!(late, Err(TpError::Protocol(_))), "{late:?}");
    }

    #[test]
    fn a_point_whose_mailboxes_cannot_be_numbered_does_not_take_those_of_another() {
        let fabric = Fabric::new(2, 2 * CHANNELS_PER_POINT, 1, Link { latency: Duration::ZERO });
        let mut out = [0f32; 1];
        for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
            // Twice the first is 2⁶⁴, twice the second 2⁶⁴ + 2: the numbers of points 0 and 1.
            for point in [1 << (usize::BITS - 1), (1 << (usize::BITS - 1)) + 1, usize::MAX, 2] {
                let refused = all_reduce(&fabric.endpoint(0), algorithm, point, 1, &[1.0], &mut out, Duration::ZERO);
                assert!(matches!(refused, Err(TpError::Protocol(_))), "{algorithm:?} at point {point}: {refused:?}");
            }
        }
        assert_eq!(fabric.puts(), 0);
    }

    #[test]
    fn a_world_of_one_is_the_identity() {
        let mut out = [0f32; 3];
        all_reduce(&Loopback, Algorithm::OneShot, 0, 1, &[1.0, 2.0, 3.0], &mut out, WAIT).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0]);
        assert!(matches!(all_reduce(&Loopback, Algorithm::Ring, 0, 1, &[1.0], &mut out, WAIT), Err(TpError::Protocol(_))));
    }
}

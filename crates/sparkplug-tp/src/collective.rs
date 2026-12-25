//! Double-buffered collectives of two ranks over the transport seam: all-reduce, reduce-scatter
//! and all-gather as one state machine per exchange point.
//!
//! [`crate::allreduce`] proves the one-shot exchange and names its limit, the reuse rule: a
//! mailbox holds one message, so a rank may come back to an exchange point only because some
//! *other* exchange point in between forced its peer to read. That is a property of the whole
//! step graph. Here it becomes a property of one exchange point:
//!
//! - an exchange point has **two banks** (two mailboxes per direction), used in turn: round
//!   `u` of the point uses bank `u mod 2` and the flag value `u · 128 + point + 1`;
//! - a rank moves through a point in strict alternation, **post** then **complete**.
//!
//! A rank overwrites a bank when it posts round `u + 2`. It can only do so after it completed
//! round `u + 1`, which needed the peer's round `u + 1` values, which the peer posted after it
//! completed — that is, read — round `u`. So the peer is done with the bank before it is
//! written again, in every interleaving and whatever else the graph contains: a loop over a
//! single exchange point is safe (the shape of gate G-T1 of ADR-009), and so is a rank that
//! posts at several points before it completes any of them (the overlap of
//! [`crate::overlap`]). With one bank the same loop loses a message; the tests enumerate the
//! interleavings of both.
//!
//! When every point is used once per step, the round is the step number and the bank is
//! `step & 1`: a constant of the graph launch, as the flag value already is in ADR-009.
//!
//! Operations are split into `post`, a non-blocking `poll` and a blocking `wait`, so that a
//! caller — a test that enumerates schedules, or the discrete-event simulator — decides what
//! runs between the two halves of an exchange.
//!
//! [`Collectives::sealed`] puts a seal on every message ([`crate::seal`]) and looks at that of the
//! peer before it uses one of its values. The exchanges are the same, and so are their sums.
use crate::seal::{self, Witness};
use crate::transport::Transport;
use crate::TpError;
use std::ops::Range;
use std::time::Duration;

/// Mailboxes of an exchange point per direction.
pub const BANKS: usize = 2;
/// Distance between the flag values of two rounds of one point (ADR-009: `round · 128 + point + 1`).
pub const SEQ_STRIDE: u64 = 128;
/// The collectives are written for the world ADR-009 plans.
pub const WORLD: usize = 2;

/// Refuse the graph at planning time as well as when opening the collectives.
pub(crate) fn check_points(points: usize) -> Result<(), TpError> {
    if points as u64 > SEQ_STRIDE {
        return Err(TpError::Protocol(format!("{points} exchange points do not fit a sequence stride of {SEQ_STRIDE}")));
    }
    Ok(())
}

/// Mailboxes per direction a transport must offer for `points` exchange points.
pub const fn channels(points: usize) -> usize {
    points * BANKS
}

/// The mailbox of bank `bank` of exchange point `point`.
pub const fn channel(point: usize, bank: usize) -> usize {
    point * BANKS + bank
}

/// The flag value of round `round` at exchange point `point`: never 0, and growing on each bank.
pub const fn sequence(round: u64, point: usize) -> u64 {
    round * SEQ_STRIDE + point as u64 + 1
}

/// The part of `n` values that rank `rank` owns when rank 0 owns the first `split`.
pub const fn own_range(rank: usize, split: usize, n: usize) -> Range<usize> {
    if rank == 0 {
        0..split
    } else {
        split..n
    }
}

/// What an exchange does with the values of the two ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Each rank gives `n` values and gets `p0 + p1`, added once in rank order: the same bits on both.
    AllReduce,
    /// Each rank gives `n` values and gets its own part of `p0 + p1`: rank 0 the first `split`
    /// values, rank 1 the rest. Only the peer's part travels: half the bytes of an all-reduce.
    ReduceScatter { split: usize },
    /// Each rank gives its own values and gets rank 0's followed by rank 1's.
    AllGather,
}

/// The answer of a non-blocking completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poll {
    /// The exchange is complete and `out` is filled.
    Ready,
    /// The peer's values have not arrived. Nothing changed.
    Pending,
}

/// What a rank has done so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Completed exchanges.
    pub rounds: u64,
    /// FP32 values written to the peer, without the seals.
    pub values_sent: u64,
    /// The most exchange points that were posted and not yet completed at one time.
    pub max_outstanding: usize,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
    op: Op,
    /// Values this rank keeps in its send area for the completion.
    kept: usize,
    /// This rank's witness when it posted. The peer posted its half behind the same work.
    witness: Witness,
}

struct Point {
    capacity: usize,
    /// Rounds started at this point.
    round: u64,
    pending: Option<Pending>,
    /// What this rank contributed, per bank: the send area of ADR-009's exchange window.
    send: Vec<Vec<f32>>,
    /// The last message with its seal, if there are seals.
    message: Vec<f32>,
    /// The peer's values of the round in completion, and room for a seal.
    received: Vec<f32>,
}

/// Room for `values` values. A capacity that no memory holds is an error of the plan it comes from, and
/// does not end the process as a plain allocation would.
fn room(point: usize, values: usize) -> Result<Vec<f32>, TpError> {
    let mut room = Vec::new();
    room.try_reserve_exact(values).map_err(|e| TpError::Protocol(format!("exchange point {point} with room for {values} values: {e}")))?;
    Ok(room)
}

/// One rank's end of every exchange point.
pub struct Collectives<'t> {
    transport: &'t dyn Transport,
    banks: usize,
    points: Vec<Point>,
    outstanding: usize,
    stats: Stats,
    sealed: bool,
    witness: Witness,
}

impl<'t> Collectives<'t> {
    /// Exchange points `0..capacities.len()`; point `p` carries at most `capacities[p]` values
    /// per rank. The transport needs [`channels`]`(capacities.len())` mailboxes per direction.
    pub fn new(transport: &'t dyn Transport, capacities: &[usize]) -> Result<Self, TpError> {
        Self::with_banks(transport, capacities, BANKS)
    }

    /// As [`Collectives::new`] with `banks` banks per point. One bank is the one-shot mailbox of
    /// [`crate::allreduce`], kept to show what the second bank is for; the step graph of ADR-009
    /// is correct with one only by its reuse rule.
    pub fn with_banks(transport: &'t dyn Transport, capacities: &[usize], banks: usize) -> Result<Self, TpError> {
        if transport.world() > WORLD {
            return Err(TpError::Unavailable(format!("the double-buffered collectives are written for two ranks, not {}", transport.world())));
        }
        if !(1..=BANKS).contains(&banks) {
            return Err(TpError::Protocol(format!("{banks} banks per exchange point")));
        }
        check_points(capacities.len())?;
        let at = |(point, &capacity): (usize, &usize)| -> Result<Point, TpError> {
            let mut received = room(point, capacity.saturating_add(seal::WORDS))?;
            received.resize(capacity + seal::WORDS, 0.0);
            let send = (0..banks).map(|_| room(point, capacity)).collect::<Result<_, _>>()?;
            Ok(Point { capacity, round: 0, pending: None, send, message: Vec::new(), received })
        };
        let points = capacities.iter().enumerate().map(at).collect::<Result<_, _>>()?;
        Ok(Collectives { transport, banks, points, outstanding: 0, stats: Stats::default(), sealed: false, witness: Witness::default() })
    }

    /// As [`Collectives::new`], with a seal on every message. The mailboxes of the transport need
    /// room for [`seal::WORDS`] values more than `capacities` says.
    pub fn sealed(transport: &'t dyn Transport, capacities: &[usize]) -> Result<Self, TpError> {
        Ok(Collectives { sealed: true, ..Self::new(transport, capacities)? })
    }

    /// Folds `words` into this rank's witness: what it has computed for itself, its peer has to have
    /// computed too, and the messages posted from here on rest on. Under seals each rank refuses what
    /// the other posts behind other words.
    pub fn agree(&mut self, words: impl IntoIterator<Item = u32>) {
        self.witness.fold(words);
    }

    /// The witness as it is now.
    pub fn witness(&self) -> Witness {
        self.witness
    }

    pub fn rank(&self) -> usize {
        self.transport.rank()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Rounds started at `point`.
    pub fn round(&self, point: usize) -> u64 {
        self.points[point].round
    }

    /// Whether `point` is posted and not yet completed.
    pub fn is_posted(&self, point: usize) -> bool {
        self.points[point].pending.is_some()
    }

    /// The mailbox and the flag value a posted point waits for.
    pub fn awaiting(&self, point: usize) -> Option<(usize, u64)> {
        let p = self.points.get(point)?;
        // A posted point has started its round: the round in completion is the one before.
        p.pending.map(|_| (channel(point, ((p.round - 1) % self.banks as u64) as usize), sequence(p.round - 1, point)))
    }

    fn point(&mut self, point: usize) -> Result<&mut Point, TpError> {
        let count = self.points.len();
        self.points.get_mut(point).ok_or_else(|| TpError::Protocol(format!("exchange point {point} of {count}")))
    }

    /// First half of an exchange: leaves this rank's values in the send area of the round's bank
    /// and writes the peer's share into the peer's bank. Never waits.
    pub fn post(&mut self, point: usize, op: Op, values: &[f32]) -> Result<(), TpError> {
        let (rank, world, banks) = (self.transport.rank(), self.transport.world(), self.banks);
        let (transport, sealed, witness) = (self.transport, self.sealed, self.witness);
        let p = self.point(point)?;
        if p.pending.is_some() {
            // An abort leaves points like this one behind. Then that is what went wrong, not the caller's order.
            if transport.is_aborted() {
                return Err(TpError::Aborted);
            }
            return Err(TpError::Protocol(format!("exchange point {point} is posted twice: round {} is not complete", p.round - 1)));
        }
        if values.len() > p.capacity {
            return Err(TpError::Protocol(format!("{} values at exchange point {point} of capacity {}", values.len(), p.capacity)));
        }
        // What stays for the completion and what travels.
        let (kept, sent) = match op {
            Op::AllReduce | Op::AllGather => (0..values.len(), 0..values.len()),
            Op::ReduceScatter { split } => {
                if split > values.len() || (world == 1 && split != values.len()) {
                    return Err(TpError::Protocol(format!("a reduce-scatter of {} values split at {split} in a world of {world}", values.len())));
                }
                (own_range(rank, split, values.len()), own_range(1 - rank.min(1), split, values.len()))
            }
        };
        let bank = (p.round % banks as u64) as usize;
        let seq = sequence(p.round, point);
        if world == WORLD {
            let mut message = &values[sent.clone()];
            if sealed {
                p.message.clear();
                p.message.extend_from_slice(message);
                seal::close(&mut p.message, seq, witness);
                message = &p.message;
            }
            transport.put(1 - rank, channel(point, bank), seq, message)?;
        }
        p.send[bank].clear();
        p.send[bank].extend_from_slice(&values[kept.clone()]);
        p.pending = Some(Pending { op, kept: kept.len(), witness });
        p.round += 1;
        self.outstanding += 1;
        self.stats.max_outstanding = self.stats.max_outstanding.max(self.outstanding);
        if world == WORLD {
            self.stats.values_sent += sent.len() as u64;
        }
        Ok(())
    }

    /// Second half without waiting: [`Poll::Pending`] while the peer's values are not there.
    pub fn poll(&mut self, point: usize, out: &mut [f32]) -> Result<Poll, TpError> {
        match self.complete(point, out, Duration::ZERO) {
            Ok(()) => Ok(Poll::Ready),
            Err(TpError::Timeout { .. }) => Ok(Poll::Pending),
            Err(e) => Err(e),
        }
    }

    /// Second half: spins until the peer's values of this round are there, then fills `out`.
    /// After an error `out` is as it was and the point is still posted, so that after a
    /// [`TpError::Timeout`] it may be waited for again.
    pub fn wait(&mut self, point: usize, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        self.complete(point, out, timeout)
    }

    fn complete(&mut self, point: usize, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let (rank, world, banks) = (self.transport.rank(), self.transport.world(), self.banks);
        let (transport, sealed) = (self.transport, self.sealed);
        let p = self.point(point)?;
        let Some(Pending { op, kept, witness }) = p.pending else {
            return Err(TpError::Protocol(format!("exchange point {point} is completed before it is posted")));
        };
        let round = p.round - 1;
        let bank = (round % banks as u64) as usize;
        // How many values the peer sends: its partial, this rank's part of it, or its own values.
        let theirs = match op {
            Op::AllReduce | Op::ReduceScatter { .. } => kept,
            Op::AllGather => out
                .len()
                .checked_sub(kept)
                .filter(|&n| n <= p.capacity)
                .ok_or_else(|| TpError::Protocol(format!("an all-gather of {kept} own values into {}", out.len())))?,
        };
        let expected = if op == Op::AllGather { kept + theirs } else { kept };
        if out.len() != expected || (world == 1 && theirs != 0 && op == Op::AllGather) {
            return Err(TpError::Protocol(format!("{op:?} at exchange point {point} gives {expected} values, the output holds {}", out.len())));
        }
        let mine = &p.send[bank];
        if world == 1 {
            out.copy_from_slice(mine);
        } else {
            let (mailbox, seq) = (channel(point, bank), sequence(round, point));
            let message = &mut p.received[..if sealed { theirs + seal::WORDS } else { theirs }];
            transport.get(1 - rank, mailbox, seq, message, timeout)?;
            let theirs = if sealed { seal::open(message, 1 - rank, mailbox, seq, witness)? } else { message };
            let (first, second) = if rank == 0 { (&mine[..], theirs) } else { (theirs, &mine[..]) };
            match op {
                // Rank order: p0 + p1 on both ranks.
                Op::AllReduce | Op::ReduceScatter { .. } => out.iter_mut().zip(first.iter().zip(second.iter())).for_each(|(o, (&a, &b))| *o = a + b),
                Op::AllGather => {
                    out[..first.len()].copy_from_slice(first);
                    out[first.len()..].copy_from_slice(second);
                }
            }
        }
        p.pending = None;
        self.outstanding -= 1;
        self.stats.rounds += 1;
        Ok(())
    }

    /// `out = p0 + p1`, the same bits on both ranks.
    pub fn all_reduce(&mut self, point: usize, partial: &[f32], out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        self.post(point, Op::AllReduce, partial)?;
        self.wait(point, out, timeout)
    }

    /// `out` = this rank's part of `p0 + p1`: the first `split` values on rank 0, the rest on rank 1.
    pub fn reduce_scatter(&mut self, point: usize, split: usize, partial: &[f32], out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        self.post(point, Op::ReduceScatter { split }, partial)?;
        self.wait(point, out, timeout)
    }

    /// `out` = rank 0's values followed by rank 1's.
    pub fn all_gather(&mut self, point: usize, mine: &[f32], out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        self.post(point, Op::AllGather, mine)?;
        self.wait(point, out, timeout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allreduce::{self, Algorithm};
    use crate::simlink::{SimFabric, Wire};
    use crate::transport::{Fabric, Link, Loopback};

    const WAIT: Duration = Duration::from_secs(20);
    const NO_DELAY: Link = Link { latency: Duration::ZERO };

    /// Values of very different magnitude, so that the order of an addition shows in the bits.
    fn partial(rank: usize, round: u64, n: usize) -> Vec<f32> {
        (0..n).map(|i| ((rank * 7919 + i * 104_729 + round as usize * 31) % 1000) as f32 * 10f32.powi(rank as i32 * 3 - 4) + 1e-3 * i as f32).collect()
    }

    fn sum(round: u64, n: usize) -> Vec<u32> {
        partial(0, round, n).iter().zip(partial(1, round, n)).map(|(a, b)| (a + b).to_bits()).collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn flag_values_are_those_of_adr_009_and_the_banks_alternate() {
        assert_eq!(sequence(0, 0), 1);
        assert_eq!(sequence(7, 110), 7 * 128 + 110 + 1);
        assert_eq!((channels(111), channel(110, 1)), (222, 221));
        let fabric = Fabric::new(2, channels(2), 4, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let (mut ca, mut cb) = (Collectives::new(&a, &[4, 4]).unwrap(), Collectives::new(&b, &[4, 4]).unwrap());
        let mut out = [0f32; 4];
        for round in 0..6u64 {
            ca.post(1, Op::AllReduce, &[1.0; 4]).unwrap();
            assert_eq!(ca.awaiting(1), Some((channel(1, (round % 2) as usize), round * 128 + 2)));
            cb.post(1, Op::AllReduce, &[2.0; 4]).unwrap();
            assert_eq!(ca.poll(1, &mut out).unwrap(), Poll::Ready);
            assert_eq!(cb.poll(1, &mut out).unwrap(), Poll::Ready);
            assert_eq!((out, ca.round(1), ca.is_posted(1), ca.awaiting(1)), ([3.0; 4], round + 1, false, None));
        }
        assert_eq!((ca.round(0), ca.stats().rounds, ca.stats().values_sent, ca.stats().max_outstanding), (0, 6, 24, 1));
    }

    #[test]
    fn both_ranks_get_the_bits_of_the_one_shot_all_reduce() {
        const ROUNDS: u64 = 200;
        const N: usize = 96;
        let points = 3usize;
        let fabric = Fabric::new(2, channels(points), N, NO_DELAY);
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let endpoint = fabric.endpoint(rank);
                    scope.spawn(move || {
                        let mut c = Collectives::new(&endpoint, &[N; 3]).unwrap();
                        (0..ROUNDS)
                            .map(|round| {
                                let mut out = vec![0f32; N];
                                c.all_reduce((round % points as u64) as usize, &partial(rank, round, N), &mut out, WAIT).unwrap();
                                out
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        // The reference: the one-shot all-reduce of `allreduce`, on its own fabric.
        let one_shot = Fabric::new(2, 2 * allreduce::CHANNELS_PER_POINT, N, NO_DELAY);
        let reference = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let endpoint = one_shot.endpoint(rank);
                    scope.spawn(move || {
                        (0..ROUNDS)
                            .map(|round| {
                                let mut out = vec![0f32; N];
                                allreduce::all_reduce(&endpoint, Algorithm::OneShot, (round % 2) as usize, round + 1, &partial(rank, round, N), &mut out, WAIT)
                                    .unwrap();
                                out
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        for round in 0..ROUNDS {
            let want = sum(round, N);
            for rank in 0..2 {
                assert_eq!(bits(&results[rank][round as usize]), want, "rank {rank}, round {round}");
                assert_eq!(bits(&reference[rank][round as usize]), want, "one-shot, rank {rank}, round {round}");
            }
        }
        assert_eq!((fabric.puts(), fabric.bytes()), (2 * ROUNDS, 2 * ROUNDS * 4 * N as u64));
    }

    /// The loop of gate G-T1: one exchange point, used again and again by two free-running
    /// threads. The one-shot mailbox cannot do this (`allreduce` test
    /// "a_reused_one_shot_mailbox_is_reported_not_summed").
    #[test]
    fn a_loop_over_one_exchange_point_is_safe_with_two_banks() {
        const ROUNDS: u64 = 20_000;
        const N: usize = 8;
        let fabric = Fabric::new(2, channels(1), N, NO_DELAY);
        std::thread::scope(|scope| {
            for rank in 0..2usize {
                let endpoint = fabric.endpoint(rank);
                scope.spawn(move || {
                    let mut c = Collectives::new(&endpoint, &[N]).unwrap();
                    let mut out = vec![0f32; N];
                    for round in 0..ROUNDS {
                        // Uneven pace: each rank stalls at its own rounds, before and after its post.
                        if (round * 2_654_435_761 + rank as u64 * 97) % 61 == 0 {
                            std::thread::yield_now();
                        }
                        c.post(0, Op::AllReduce, &partial(rank, round, N)).unwrap();
                        if (round * 40_503 + rank as u64 * 13) % 53 == 0 {
                            std::thread::yield_now();
                        }
                        c.wait(0, &mut out, WAIT).unwrap();
                        assert_eq!(bits(&out), sum(round, N), "rank {rank}, round {round}");
                    }
                    assert_eq!(c.stats().max_outstanding, 1);
                });
            }
        });
        assert_eq!(fabric.puts(), 2 * ROUNDS);
    }

    /// What one rank does next in the single-point loop: post when `pc` is even, complete when odd.
    fn act(c: &mut Collectives<'_>, rank: usize, pc: usize, n: usize) -> Result<Poll, TpError> {
        let round = (pc / 2) as u64;
        if pc % 2 == 0 {
            c.post(0, Op::AllReduce, &partial(rank, round, n)).map(|()| Poll::Ready)
        } else {
            let mut out = vec![0f32; n];
            let poll = c.poll(0, &mut out)?;
            if poll == Poll::Ready && bits(&out) != sum(round, n) {
                return Err(TpError::Protocol(format!("rank {rank} added the wrong values in round {round}")));
            }
            Ok(poll)
        }
    }

    /// Runs every interleaving of two ranks that each loop `rounds` times over one exchange
    /// point. Returns (interleavings that ran to the end, interleavings that ended in an error).
    fn interleavings(rounds: usize, banks: usize) -> (u64, u64) {
        const N: usize = 3;
        let actions = 2 * rounds;
        let (mut complete, mut failed) = (0u64, 0u64);
        // A schedule is the set of time slots in which rank 1 moves.
        for schedule in 0u64..1 << (2 * actions) {
            if schedule.count_ones() as usize != actions {
                continue;
            }
            let fabric = SimFabric::new(channels(1), N, Wire::INSTANT);
            let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
            let mut c = [Collectives::with_banks(&a, &[N], banks).unwrap(), Collectives::with_banks(&b, &[N], banks).unwrap()];
            let mut pc = [0usize; 2];
            let mut outcome = Some(Ok(()));
            for slot in 0..2 * actions {
                let rank = (schedule >> slot & 1) as usize;
                match act(&mut c[rank], rank, pc[rank], N) {
                    Ok(Poll::Ready) => pc[rank] += 1,
                    // The rank would spin here: this order of moves cannot happen.
                    Ok(Poll::Pending) => {
                        outcome = None;
                        break;
                    }
                    Err(e) => {
                        outcome = Some(Err(e));
                        break;
                    }
                }
            }
            match outcome {
                Some(Ok(())) => complete += 1,
                Some(Err(TpError::Protocol(_))) => failed += 1,
                Some(Err(other)) => panic!("{other:?}"),
                None => {}
            }
        }
        (complete, failed)
    }

    #[test]
    fn every_interleaving_of_a_single_point_loop_is_safe_with_two_banks_and_not_with_one() {
        let mut counts = Vec::new();
        for rounds in 1..=4 {
            let (complete, failed) = interleavings(rounds, 2);
            assert!(complete > 0 && failed == 0, "two banks, {rounds} rounds: {complete} complete, {failed} failed");
            let (single_complete, single_failed) = interleavings(rounds, 1);
            // With one bank a rank that posts its next round before the peer has read the last
            // one overwrites it, and the transport reports that. It takes two rounds to happen.
            assert_eq!(single_failed > 0, rounds >= 2, "one bank, {rounds} rounds: {single_failed} failed");
            // Whatever one bank survives two banks survive, and from two rounds on they survive more.
            assert!(complete >= single_complete && single_complete > 0, "{rounds} rounds");
            assert_eq!(complete > single_complete, rounds >= 2, "{rounds} rounds");
            counts.push((complete, single_complete, single_failed));
        }
        // The counts themselves, so that a change of the protocol shows. Per number of rounds:
        // orders of the moves that run to the end with two banks (4 · 6^(rounds − 1)); with one
        // bank those that do (4^rounds: the ranks never overlap two rounds) and those that
        // lose a message.
        assert_eq!(counts, [(4, 4, 0), (24, 16, 12), (144, 64, 188), (864, 256, 2600)]);
    }

    #[test]
    fn a_rank_may_post_at_several_points_before_it_completes_any() {
        const N: usize = 16;
        let fabric = Fabric::new(2, channels(3), N, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let (mut ca, mut cb) = (Collectives::new(&a, &[N; 3]).unwrap(), Collectives::new(&b, &[N; 3]).unwrap());
        let (mut out_a, mut out_b) = (vec![0f32; N], vec![0f32; N]);
        for step in 0..50u64 {
            // Rank 0 posts 0, 1, 2 and completes 2, 0, 1; rank 1 posts 2, 0, 1 and completes in order.
            for point in [0usize, 1, 2] {
                ca.post(point, Op::AllReduce, &partial(0, step * 3 + point as u64, N)).unwrap();
            }
            assert_eq!(ca.poll(2, &mut out_a).unwrap(), Poll::Pending, "nothing arrived yet");
            for point in [2usize, 0, 1] {
                cb.post(point, Op::AllReduce, &partial(1, step * 3 + point as u64, N)).unwrap();
            }
            for point in [2usize, 0, 1] {
                assert_eq!(ca.poll(point, &mut out_a).unwrap(), Poll::Ready);
                assert_eq!(bits(&out_a), sum(step * 3 + point as u64, N), "rank 0, step {step}, point {point}");
            }
            for point in [0usize, 1, 2] {
                cb.wait(point, &mut out_b, WAIT).unwrap();
                assert_eq!(bits(&out_b), sum(step * 3 + point as u64, N), "rank 1, step {step}, point {point}");
            }
        }
        assert_eq!((ca.stats().max_outstanding, cb.stats().max_outstanding, ca.stats().rounds), (3, 3, 150));
    }

    #[test]
    fn reduce_scatter_then_all_gather_is_an_all_reduce_with_half_the_bytes_per_round() {
        const N: usize = 40;
        for split in [0usize, 1, 13, 20, 39, 40] {
            let fabric = Fabric::new(2, channels(3), N, NO_DELAY);
            let outs = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..2usize)
                    .map(|rank| {
                        let endpoint = fabric.endpoint(rank);
                        scope.spawn(move || {
                            let mut c = Collectives::new(&endpoint, &[N; 3]).unwrap();
                            let p = partial(rank, split as u64, N);
                            let own = own_range(rank, split, N);
                            let (mut part, mut gathered, mut reduced) = (vec![0f32; own.len()], vec![0f32; N], vec![0f32; N]);
                            c.reduce_scatter(0, split, &p, &mut part, WAIT).unwrap();
                            let after_scatter = c.stats().values_sent;
                            c.all_gather(1, &part, &mut gathered, WAIT).unwrap();
                            let after_gather = c.stats().values_sent;
                            c.all_reduce(2, &p, &mut reduced, WAIT).unwrap();
                            (part, gathered, reduced, after_scatter, after_gather - after_scatter)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
            });
            let want = sum(split as u64, N);
            for (rank, (part, gathered, reduced, scattered, gathered_values)) in outs.iter().enumerate() {
                let own = own_range(rank, split, N);
                assert_eq!(bits(part), want[own.clone()], "split {split}, rank {rank}: its part of the sum");
                assert_eq!(bits(gathered), want, "split {split}, rank {rank}: scatter then gather");
                assert_eq!(bits(reduced), want, "split {split}, rank {rank}: all-reduce");
                // The scatter sends the peer's part, the gather the own part: N values in two
                // rounds, where the all-reduce sends N in one.
                assert_eq!((*scattered as usize, *gathered_values as usize), (N - own.len(), own.len()), "split {split}, rank {rank}");
            }
        }
    }

    #[test]
    fn all_gather_orders_by_rank_and_takes_unequal_parts() {
        let fabric = Fabric::new(2, channels(1), 8, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let (mut ca, mut cb) = (Collectives::new(&a, &[8]).unwrap(), Collectives::new(&b, &[8]).unwrap());
        ca.post(0, Op::AllGather, &[1.0, 2.0, 3.0]).unwrap();
        cb.post(0, Op::AllGather, &[10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
        let (mut out_a, mut out_b) = ([0f32; 8], [0f32; 8]);
        ca.wait(0, &mut out_a, WAIT).unwrap();
        cb.wait(0, &mut out_b, WAIT).unwrap();
        assert_eq!(out_a, [1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(out_a, out_b);
        // An output that disagrees with what the peer sent is a protocol error, not a short copy.
        ca.post(0, Op::AllGather, &[1.0]).unwrap();
        cb.post(0, Op::AllGather, &[2.0, 3.0]).unwrap();
        assert!(matches!(ca.wait(0, &mut [0f32; 2], WAIT), Err(TpError::Protocol(_))));
        assert!(matches!(ca.wait(0, &mut [0f32; 0], WAIT), Err(TpError::Protocol(_))));
        ca.wait(0, &mut out_a[..3], WAIT).unwrap();
        assert_eq!(out_a[..3], [1.0, 2.0, 3.0]);
    }

    #[test]
    fn the_protocol_is_checked() {
        let fabric = Fabric::new(2, channels(2), 4, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let mut c = Collectives::new(&a, &[4, 2]).unwrap();
        let mut out = [0f32; 4];
        assert!(matches!(c.poll(0, &mut out), Err(TpError::Protocol(_))), "completed before posted");
        assert!(matches!(c.post(2, Op::AllReduce, &[1.0]), Err(TpError::Protocol(_))), "no such point");
        assert!(matches!(c.post(1, Op::AllReduce, &[1.0; 3]), Err(TpError::Protocol(_))), "over the capacity of the point");
        assert!(matches!(c.post(0, Op::ReduceScatter { split: 5 }, &[1.0; 4]), Err(TpError::Protocol(_))), "split past the end");
        c.post(0, Op::AllReduce, &[1.0; 4]).unwrap();
        assert!(matches!(c.post(0, Op::AllReduce, &[1.0; 4]), Err(TpError::Protocol(_))), "posted twice");
        assert_eq!(c.poll(0, &mut out).unwrap(), Poll::Pending);
        assert!(matches!(c.wait(0, &mut out, Duration::from_millis(5)), Err(TpError::Timeout { .. })));
        assert!(matches!(c.poll(0, &mut out[..3]), Err(TpError::Protocol(_))), "output of the wrong size");
        // The peer answers with another size: reported by the transport, and the point stays posted.
        let mut peer = Collectives::new(&b, &[4, 2]).unwrap();
        peer.post(0, Op::AllReduce, &[1.0; 3]).unwrap();
        assert!(matches!(c.poll(0, &mut out), Err(TpError::Protocol(_))));
        assert!(c.is_posted(0));

        assert!(matches!(Collectives::with_banks(&a, &[4], 3), Err(TpError::Protocol(_))));
        assert!(matches!(Collectives::new(&a, &[1; 129]), Err(TpError::Protocol(_))), "129 points and a stride of 128");
        let three = Fabric::new(3, channels(1), 4, NO_DELAY);
        assert!(matches!(Collectives::new(&three.endpoint(0), &[4]), Err(TpError::Unavailable(_))));
    }

    /// All points are posted before the first is completed, so the witness has moved on by then.
    #[test]
    fn a_seal_changes_no_value_and_adds_four_words_to_a_message() {
        const N: usize = 40;
        const OPS: [Op; 3] = [Op::AllReduce, Op::ReduceScatter { split: 13 }, Op::AllGather];
        let run = |sealed: bool| {
            let fabric = Fabric::new(2, channels(OPS.len()), N + seal::WORDS, NO_DELAY);
            let ends = [0, 1].map(|rank| fabric.endpoint(rank));
            let make = if sealed { Collectives::sealed } else { Collectives::new };
            let mut ranks = ends.each_ref().map(|end| make(end, &[N; OPS.len()]).unwrap());
            let mut outs = Vec::new();
            for round in 0..6 {
                let n = N - round as usize;
                for (rank, c) in ranks.iter_mut().enumerate() {
                    for (point, op) in OPS.into_iter().enumerate() {
                        c.agree([round as u32, point as u32]);
                        c.post(point, op, &partial(rank, round, n)).unwrap();
                    }
                }
                for (rank, c) in ranks.iter_mut().enumerate() {
                    for (point, gives) in [n, own_range(rank, 13, n).len(), 2 * n].into_iter().enumerate() {
                        let mut out = vec![0f32; gives];
                        c.wait(point, &mut out, WAIT).unwrap();
                        outs.push(bits(&out));
                    }
                }
            }
            (outs, ranks.map(|c| c.stats()), fabric.puts(), fabric.bytes())
        };
        let ((plain, plain_stats, plain_puts, plain_bytes), (sealed, sealed_stats, puts, bytes)) = (run(false), run(true));
        assert_eq!((plain, plain_stats, plain_puts), (sealed, sealed_stats, puts));
        assert_eq!(bytes - plain_bytes, puts * 4 * seal::WORDS as u64);
    }

    /// Rank 1 is played by hand here: what it sends is damaged, or rests on other work.
    #[test]
    fn values_behind_a_wrong_seal_are_not_used() {
        const N: usize = 8;
        let behind = |words: &[u32]| {
            let mut witness = Witness::default();
            witness.fold(words.iter().copied());
            witness
        };
        let (channel, seq) = (channel(0, 0), sequence(0, 0));
        let (damaged, diverged) = (TpError::Damaged { src: 1, channel, seq }, TpError::Diverged { src: 1, channel, seq });
        for (op, gives) in [(Op::AllReduce, N), (Op::ReduceScatter { split: N }, N), (Op::AllGather, 2 * N)] {
            for (flip, words, want) in [(0, 1, Ok(())), (1, 1, Err(&damaged)), (0, 2, Err(&diverged)), (1, 2, Err(&damaged))] {
                let fabric = Fabric::new(2, channels(1), N + seal::WORDS, NO_DELAY);
                let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
                let mut c = Collectives::sealed(&a, &[N]).unwrap();
                c.agree([1]);
                c.post(0, op, &partial(0, 0, N)).unwrap();
                // What this rank does after the post is not what the message rests on.
                c.agree([5]);
                let mut message = partial(1, 0, N);
                seal::close(&mut message, seq, behind(&[words]));
                message[3] = f32::from_bits(message[3].to_bits() ^ flip);
                b.put(0, channel, seq, &message).unwrap();
                let mut out = vec![7f32; gives];
                assert_eq!(c.wait(0, &mut out, WAIT).as_ref().copied(), want, "{op:?}");
                assert_eq!((c.is_posted(0), out.iter().all(|&v| v == 7.0)), (want.is_err(), want.is_err()), "{op:?}: {out:?}");
            }
        }
    }

    #[test]
    fn two_ranks_that_have_parted_refuse_each_other() {
        let fabric = Fabric::new(2, channels(2), 4 + seal::WORDS, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let (mut ca, mut cb) = (Collectives::sealed(&a, &[4, 4]).unwrap(), Collectives::sealed(&b, &[4, 4]).unwrap());
        let mut out = [0f32; 4];
        // The same expert, then another one: the first exchange still holds.
        for (point, experts) in [[17, 17], [3, 4]].into_iter().enumerate() {
            for (c, expert) in [&mut ca, &mut cb].into_iter().zip(experts) {
                c.agree([expert]);
                c.post(point, Op::AllReduce, &[1.0; 4]).unwrap();
            }
        }
        for (src, c) in [(1, &mut ca), (0, &mut cb)] {
            assert_eq!(c.poll(0, &mut out), Ok(Poll::Ready));
            assert_eq!(c.poll(1, &mut out), Err(TpError::Diverged { src, channel: channel(1, 0), seq: sequence(0, 1) }));
        }
        assert_ne!(ca.witness(), cb.witness());
    }

    #[test]
    fn a_capacity_that_no_memory_holds_is_refused() {
        for capacity in [usize::MAX, usize::MAX - seal::WORDS, usize::MAX / 4, isize::MAX as usize / 4] {
            for banks in 1..=BANKS {
                let refused = Collectives::with_banks(&Loopback, &[4, capacity], banks).err();
                assert!(matches!(&refused, Some(TpError::Protocol(why)) if why.contains("exchange point 1")), "{capacity}: {refused:?}");
            }
        }
        // None at all is a capacity: what it carries is the flag.
        let mut c = Collectives::sealed(&Loopback, &[0]).unwrap();
        c.all_reduce(0, &[], &mut [], WAIT).unwrap();
        assert!(matches!(c.all_reduce(0, &[1.0], &mut [0.0], WAIT), Err(TpError::Protocol(_))));
    }

    #[test]
    fn a_world_of_one_is_the_identity() {
        let mut c = Collectives::new(&Loopback, &[4]).unwrap();
        let mut out = [0f32; 3];
        c.all_reduce(0, &[1.0, 2.0, 3.0], &mut out, WAIT).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0]);
        c.reduce_scatter(0, 3, &[4.0, 5.0, 6.0], &mut out, WAIT).unwrap();
        assert_eq!(out, [4.0, 5.0, 6.0]);
        c.all_gather(0, &[7.0, 8.0, 9.0], &mut out, WAIT).unwrap();
        assert_eq!(out, [7.0, 8.0, 9.0]);
        assert!(matches!(c.post(0, Op::ReduceScatter { split: 2 }, &[1.0; 3]), Err(TpError::Protocol(_))), "nobody owns the rest");
        assert_eq!((c.stats().rounds, c.stats().values_sent), (3, 0));
    }

    #[test]
    fn a_dead_peer_times_out_and_an_abort_ends_every_wait() {
        let fabric = Fabric::new(2, channels(2), 2, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let (mut ca, mut cb) = (Collectives::new(&a, &[2, 2]).unwrap(), Collectives::new(&b, &[2, 2]).unwrap());
        let mut out = [0f32; 2];
        fabric.kill(1);
        ca.post(0, Op::AllReduce, &[1.0, 2.0]).unwrap();
        cb.post(0, Op::AllReduce, &[3.0, 4.0]).unwrap();
        assert!(matches!(ca.wait(0, &mut out, Duration::from_millis(10)), Err(TpError::Timeout { .. })), "the dead rank's write went nowhere");
        // The live rank's write arrived: the dead rank's side completes.
        cb.wait(0, &mut out, WAIT).unwrap();
        assert_eq!(out, [4.0, 6.0]);
        assert!(matches!(ca.post(0, Op::AllReduce, &[1.0, 2.0]), Err(TpError::Protocol(_))), "posted twice, while the link is up");
        a.abort();
        assert_eq!(ca.wait(0, &mut out, WAIT), Err(TpError::Aborted));
        assert_eq!(cb.post(1, Op::AllReduce, &[0.0, 0.0]), Err(TpError::Aborted));
        assert_eq!(ca.post(0, Op::AllReduce, &[1.0, 2.0]), Err(TpError::Aborted), "the round that never ended is the abort's doing");
        assert!(ca.is_posted(0) && !cb.is_posted(1));
    }
}

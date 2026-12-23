//! A two-rank link in virtual time: the loopback the collectives and the overlap simulator
//! run on when the answer must not depend on the machine the test runs on.
//!
//! [`crate::transport::Fabric`] delivers in wall-clock time between threads, which is what a
//! fallback test wants and what a timing model cannot use. Here each rank has its own clock in
//! picoseconds; a `put` stamps the message with the sender's clock, the time its bytes take on
//! the rail and the one-way base time of the link; a `get` moves the receiver's clock to the
//! arrival if it has to wait. Everything runs on one thread, in any order that lets a rank
//! wait only for what its peer has already posted, and the clocks come out the same in every
//! such order: a clock depends on the rank's own program and on the stamps of what it receives.
//!
//! The rail is a FIFO per direction, as one reliable queue pair is: a write posted while the
//! previous one is still on the wire leaves when that one has left.
use crate::projection::LinkModel;
use crate::transport::{a_message, Transport};
use crate::TpError;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Picoseconds of virtual time.
pub type Ps = u64;

/// Converts milliseconds of a model into virtual time.
pub fn ps_from_ms(ms: f64) -> Ps {
    (ms * 1e9).round() as Ps
}

pub fn ms_from_ps(ps: Ps) -> f64 {
    ps as f64 / 1e9
}

/// What a write costs on the link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wire {
    /// One-way time of a write and its flag, payload excluded.
    pub base_ps: Ps,
    /// Payload rate of the rail in bits per second.
    pub bits_per_s: f64,
}

impl Wire {
    /// No link at all: a message is there when it is posted.
    pub const INSTANT: Wire = Wire { base_ps: 0, bits_per_s: f64::INFINITY };

    /// The base time and the rail of a [`LinkModel`]. Its skew allowance has no place here: a
    /// rank that waits for a slower peer shows in the clocks.
    pub fn from_model(link: &LinkModel) -> Wire {
        Wire { base_ps: (link.base_us * 1e6).round() as Ps, bits_per_s: link.rail_gbit_s * 1e9 }
    }

    /// Time `bytes` of payload occupy the rail.
    pub fn payload_ps(&self, bytes: u64) -> Ps {
        (bytes as f64 * 8.0 / self.bits_per_s * 1e12).round() as Ps
    }
}

struct Mailbox {
    seq: u64,
    visible_at: Ps,
    values: Vec<f32>,
}

struct State {
    clock: [Ps; 2],
    /// When the rail out of each rank is free again.
    rail_free: [Ps; 2],
    waited: [Ps; 2],
    boxes: Vec<Mailbox>,
    abort: bool,
    dead: [bool; 2],
    puts: u64,
    bytes: u64,
}

/// The registered memory of two ranks and the link between them, in virtual time.
pub struct SimFabric {
    channels: usize,
    capacity: usize,
    wire: Wire,
    state: Mutex<State>,
}

impl SimFabric {
    /// Two ranks with `channels` mailboxes of `capacity` values per direction.
    pub fn new(channels: usize, capacity: usize, wire: Wire) -> Arc<Self> {
        assert!(channels >= 1);
        let boxes = (0..2 * channels).map(|_| Mailbox { seq: 0, visible_at: 0, values: Vec::new() }).collect();
        Arc::new(SimFabric {
            channels,
            capacity,
            wire,
            state: Mutex::new(State { clock: [0; 2], rail_free: [0; 2], waited: [0; 2], boxes, abort: false, dead: [false; 2], puts: 0, bytes: 0 }),
        })
    }

    pub fn endpoint(self: &Arc<Self>, rank: usize) -> SimEndpoint {
        assert!(rank < 2);
        SimEndpoint { fabric: Arc::clone(self), rank }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // A panic of another test thread must not turn into a second failure here.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The clock of `rank`.
    pub fn now(&self, rank: usize) -> Ps {
        self.state().clock[rank]
    }

    /// `rank` computes for `ps`. A clock stops at the end of time, [`Ps::MAX`], and does not start again at 0.
    pub fn advance(&self, rank: usize, ps: Ps) {
        let clock = &mut self.state().clock[rank];
        *clock = clock.saturating_add(ps);
    }

    /// Time `rank` has spent waiting for a flag.
    pub fn waited(&self, rank: usize) -> Ps {
        self.state().waited[rank]
    }

    /// The flag value of mailbox `channel` of rank `dst` as the sender left it, arrived or not.
    /// Only a simulator knows this; a rank sees [`Transport::peek`].
    pub fn posted(&self, dst: usize, channel: usize) -> u64 {
        assert!(dst < 2 && channel < self.channels, "rank {dst} has no mailbox {channel}");
        self.state().boxes[dst * self.channels + channel].seq
    }

    /// From now on nothing `rank` puts arrives.
    pub fn kill(&self, rank: usize) {
        self.state().dead[rank] = true;
    }

    /// Messages delivered so far.
    pub fn puts(&self) -> u64 {
        self.state().puts
    }

    /// Payload bytes delivered so far.
    pub fn bytes(&self) -> u64 {
        self.state().bytes
    }
}

/// One rank's view of a [`SimFabric`].
#[derive(Clone)]
pub struct SimEndpoint {
    fabric: Arc<SimFabric>,
    rank: usize,
}

impl SimEndpoint {
    fn mailbox(&self, dst: usize, src: usize, channel: usize) -> Result<usize, TpError> {
        if dst >= 2 || src >= 2 || dst == src || channel >= self.fabric.channels {
            return Err(TpError::Protocol(format!("no mailbox for rank {src} to rank {dst}, channel {channel}")));
        }
        Ok(dst * self.fabric.channels + channel)
    }
}

fn ps_of(duration: Duration) -> Ps {
    u64::try_from(duration.as_nanos().saturating_mul(1000)).unwrap_or(Ps::MAX)
}

impl Transport for SimEndpoint {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world(&self) -> usize {
        2
    }

    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        let f = &self.fabric;
        let mut s = f.state();
        if s.abort {
            return Err(TpError::Aborted);
        }
        let index = self.mailbox(dst, self.rank, channel)?;
        if payload.len() > f.capacity {
            return Err(TpError::Protocol(format!("{} values into a mailbox of {}", payload.len(), f.capacity)));
        }
        if seq == 0 || seq <= s.boxes[index].seq {
            return Err(TpError::Protocol(format!("sequence {seq} does not advance channel {channel} to rank {dst}")));
        }
        if s.dead[self.rank] {
            return Ok(());
        }
        let bytes = 4 * payload.len() as u64;
        let leaves = s.clock[self.rank].max(s.rail_free[self.rank]).saturating_add(f.wire.payload_ps(bytes));
        s.rail_free[self.rank] = leaves;
        let mailbox = &mut s.boxes[index];
        mailbox.values.clear();
        mailbox.values.extend_from_slice(payload);
        mailbox.visible_at = leaves.saturating_add(f.wire.base_ps);
        mailbox.seq = seq;
        s.puts += 1;
        s.bytes += bytes;
        Ok(())
    }

    /// Waits in virtual time: if the message is posted, the clock moves to its arrival (or by
    /// `timeout`, whichever is less). If it is not posted the rank would spin for the whole
    /// `timeout`, and the clock says so; a zero timeout is a poll and leaves the clock alone.
    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let f = &self.fabric;
        let mut s = f.state();
        if s.abort {
            return Err(TpError::Aborted);
        }
        let index = self.mailbox(self.rank, src, channel)?;
        a_message(src, channel, seq)?;
        let (seen, visible_at) = (s.boxes[index].seq, s.boxes[index].visible_at);
        if seen > seq {
            return Err(TpError::Protocol(format!("channel {channel} from rank {src} is at {seen}, past {seq}")));
        }
        let (now, budget) = (s.clock[self.rank], ps_of(timeout));
        // What is not posted, or takes until the end of time, arrives within no budget, not even an endless one.
        let arrives_in = (seen == seq && visible_at < Ps::MAX).then(|| visible_at.saturating_sub(now));
        let Some(arrives_in) = arrives_in.filter(|&ps| ps <= budget) else {
            s.clock[self.rank] = now.saturating_add(budget);
            s.waited[self.rank] = s.waited[self.rank].saturating_add(budget);
            return Err(TpError::Timeout { src, channel, seq, waited: timeout });
        };
        if s.boxes[index].values.len() != out.len() {
            return Err(TpError::Protocol(format!("channel {channel} holds {} values, {} expected", s.boxes[index].values.len(), out.len())));
        }
        s.clock[self.rank] = now + arrives_in;
        s.waited[self.rank] = s.waited[self.rank].saturating_add(arrives_in);
        out.copy_from_slice(&s.boxes[index].values);
        Ok(())
    }

    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        let s = self.fabric.state();
        let mailbox = &s.boxes[self.mailbox(self.rank, src, channel).ok()?];
        if mailbox.seq == 0 || mailbox.visible_at == Ps::MAX || mailbox.visible_at > s.clock[self.rank] {
            return None;
        }
        out.clear();
        out.extend_from_slice(&mailbox.values);
        Some(mailbox.seq)
    }

    fn abort(&self) {
        self.fabric.state().abort = true;
    }

    fn is_aborted(&self) -> bool {
        self.fabric.state().abort
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::LINK;

    const FOREVER: Duration = Duration::from_secs(3600);

    #[test]
    fn a_message_arrives_after_its_bytes_and_the_base_time() {
        let wire = Wire::from_model(&LINK);
        assert_eq!((wire.base_ps, wire.bits_per_s), (8_700_000, 98e9));
        // [3, 3072] FP32 on one rail: 3.009 µs.
        assert_eq!(wire.payload_ps(36_864), 3_009_306);
        let fabric = SimFabric::new(2, 9_216, wire);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        fabric.advance(0, 1_000_000);
        a.put(1, 0, 1, &vec![1.5; 9_216]).unwrap();
        let mut seen = Vec::new();
        assert_eq!(b.peek(0, 0, &mut seen), None, "posted, on the wire");
        assert_eq!(fabric.posted(1, 0), 1, "the simulator knows");
        let mut out = vec![0f32; 9_216];
        // A poll does not move the clock.
        assert!(matches!(b.get(0, 0, 1, &mut out, Duration::ZERO), Err(TpError::Timeout { .. })));
        assert_eq!(fabric.now(1), 0);
        b.get(0, 0, 1, &mut out, FOREVER).unwrap();
        assert_eq!(out[9_215], 1.5);
        assert_eq!((fabric.now(1), fabric.waited(1)), (1_000_000 + 3_009_306 + 8_700_000, 12_709_306));
        assert_eq!(b.peek(0, 0, &mut seen), Some(1));
        // A rank that is late does not wait.
        fabric.advance(0, 50_000_000);
        b.put(0, 1, 1, &[2.0]).unwrap();
        a.get(1, 1, 1, &mut out[..1], FOREVER).unwrap();
        assert_eq!((fabric.now(0), fabric.waited(0)), (51_000_000, 0));
        assert_eq!((fabric.puts(), fabric.bytes()), (2, 36_868));
    }

    #[test]
    fn the_rail_is_a_fifo() {
        // 1 Gb/s: 4 bytes take 32 ns.
        let fabric = SimFabric::new(2, 1, Wire { base_ps: 1_000, bits_per_s: 1e9 });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        a.put(1, 0, 1, &[1.0]).unwrap();
        a.put(1, 1, 1, &[2.0]).unwrap();
        let mut out = [0f32; 1];
        // The second write leaves when the first has left; the reader of the second waits for both.
        b.get(0, 1, 1, &mut out, FOREVER).unwrap();
        assert_eq!((out, fabric.now(1)), ([2.0], 2 * 32_000 + 1_000));
        // The first arrived earlier: no wait.
        b.get(0, 0, 1, &mut out, FOREVER).unwrap();
        assert_eq!((out, fabric.now(1)), ([1.0], 65_000));
        // After a pause the rail is free again.
        fabric.advance(0, 10_000_000);
        a.put(1, 0, 2, &[3.0]).unwrap();
        b.get(0, 0, 2, &mut out, FOREVER).unwrap();
        assert_eq!(fabric.now(1), 10_000_000 + 32_000 + 1_000);
    }

    #[test]
    fn the_protocol_checks_of_the_fabric_hold_in_virtual_time() {
        let fabric = SimFabric::new(1, 2, Wire::INSTANT);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        assert!(matches!(a.put(1, 0, 0, &[1.0]), Err(TpError::Protocol(_))));
        a.put(1, 0, 5, &[1.0]).unwrap();
        assert!(matches!(a.put(1, 0, 5, &[1.0]), Err(TpError::Protocol(_))));
        assert!(matches!(a.put(1, 0, 6, &[1.0; 3]), Err(TpError::Protocol(_))));
        assert!(matches!(a.put(0, 0, 6, &[1.0]), Err(TpError::Protocol(_))));
        assert!(matches!(a.put(1, 1, 6, &[1.0]), Err(TpError::Protocol(_))));
        let mut out = [0f32; 2];
        assert!(matches!(b.get(0, 0, 5, &mut out, FOREVER), Err(TpError::Protocol(_))), "size mismatch");
        assert!(matches!(b.get(0, 0, 4, &mut out[..1], FOREVER), Err(TpError::Protocol(_))), "the producer is past it");
        // A wait for something that is never posted costs its whole budget.
        assert!(matches!(b.get(0, 0, 6, &mut out[..1], Duration::from_micros(2_000)), Err(TpError::Timeout { .. })));
        assert_eq!((fabric.now(1), fabric.waited(1)), (2_000_000_000, 2_000_000_000));
        // Number 0 is the flag of a mailbox that was never filled: nothing to wait for, not an empty message.
        assert!(matches!(a.get(1, 0, 0, &mut [], FOREVER), Err(TpError::Protocol(_))), "sequence 0");
        fabric.kill(0);
        assert_eq!(a.put(1, 0, 6, &[9.0]), Ok(()));
        assert_eq!((fabric.posted(1, 0), fabric.puts()), (5, 1), "a dead rank delivers nothing");
        b.abort();
        assert!(a.is_aborted());
        assert_eq!(a.put(1, 0, 7, &[1.0]), Err(TpError::Aborted));
        assert_eq!(b.get(0, 0, 5, &mut out[..1], FOREVER), Err(TpError::Aborted));
    }

    /// An endless wait for a message that was never posted does not end with the one before it.
    #[test]
    fn a_wait_without_end_does_not_give_the_message_before() {
        for (timeout, ends_at) in [(Duration::MAX, Ps::MAX), (Duration::from_nanos(u64::MAX), Ps::MAX), (Duration::from_nanos(7), 1_000 + 7_000)] {
            let fabric = SimFabric::new(1, 2, Wire::INSTANT);
            let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
            fabric.advance(1, 1_000);
            a.put(1, 0, 1, &[1.0, 2.0]).unwrap();
            let mut out = [0f32; 2];
            b.get(0, 0, 1, &mut out, timeout).unwrap();
            assert_eq!((out, fabric.now(1)), ([1.0, 2.0], 1_000), "one that is there costs nothing");
            out = [-1.0; 2];
            assert_eq!(b.get(0, 0, 2, &mut out, timeout), Err(TpError::Timeout { src: 0, channel: 0, seq: 2, waited: timeout }));
            assert_eq!((out, fabric.now(1)), ([-1.0; 2], ends_at), "{timeout:?}");
            // The clock of a rank that waited for ever stands still; nothing overflows behind it.
            assert!(b.get(0, 0, 2, &mut out, timeout).is_err() && b.get(0, 0, 3, &mut out, Duration::MAX).is_err());
            fabric.advance(1, 5);
            assert_eq!((fabric.now(1), fabric.waited(1)), (Ps::MAX, Ps::MAX));
            // It can still read what is there, and what it sends has left at the end of time.
            b.get(0, 0, 1, &mut out, Duration::ZERO).unwrap();
            b.put(0, 0, 1, &[3.0]).unwrap();
            assert!(matches!(a.get(1, 0, 1, &mut out[..1], FOREVER), Err(TpError::Timeout { .. })));
        }
    }

    /// A rail without a payload rate moves nothing but flags, and that is a loss, not an overflow.
    #[test]
    fn a_rail_that_carries_nothing_delivers_only_empty_messages() {
        let fabric = SimFabric::new(2, 1, Wire { base_ps: 1_000, bits_per_s: 0.0 });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        a.put(1, 0, 1, &[]).unwrap();
        b.get(0, 0, 1, &mut [], FOREVER).unwrap();
        assert_eq!(fabric.now(1), 1_000);
        a.put(1, 1, 1, &[1.0]).unwrap();
        a.put(1, 0, 2, &[]).unwrap();
        for (channel, seq) in [(1, 1), (0, 2)] {
            // The empty one waits behind the one that never leaves.
            let mut out = vec![0f32; channel];
            assert!(matches!(b.get(0, channel, seq, &mut out, Duration::MAX), Err(TpError::Timeout { .. })), "channel {channel}");
            assert_eq!(b.peek(0, channel, &mut Vec::new()), None, "channel {channel}: behind the end of time");
        }
        assert_eq!(fabric.now(1), Ps::MAX);
    }

    #[test]
    #[should_panic(expected = "rank 0 has no mailbox 3")]
    fn a_channel_that_does_not_exist_is_not_one_of_the_other_rank() {
        SimFabric::new(3, 1, Wire::INSTANT).posted(0, 3);
    }

    /// Whatever the ranks compute and send, a clock never runs back, no message arrives before its bytes have
    /// crossed, and a wait adds to the clock what it adds to the time waited.
    #[test]
    fn clocks_only_move_forward() {
        use crate::rankops::Rng;
        for seed in 0..50 {
            let mut rng = Rng::new(0x51e0 + seed);
            let wire = Wire { base_ps: rng.below(20_000), bits_per_s: [1e9, 98e9, f64::INFINITY][rng.below(3) as usize] };
            let fabric = SimFabric::new(1, 64, wire);
            let ends = [fabric.endpoint(0), fabric.endpoint(1)];
            let mut sent: [Vec<(Ps, usize)>; 2] = Default::default();
            for _ in 0..200 {
                let rank = rng.below(2) as usize;
                let (clock, waited) = (fabric.now(rank), fabric.waited(rank));
                match rng.below(3) {
                    0 => fabric.advance(rank, rng.below(100_000)),
                    1 => {
                        let n = rng.below(65) as usize;
                        let seq = sent[rank].len() as u64 + 1;
                        ends[rank].put(1 - rank, 0, seq, &vec![seq as f32; n]).unwrap();
                        sent[rank].push((clock, n));
                        assert_eq!(fabric.now(rank), clock, "a post costs the sender no time");
                    }
                    _ => {
                        // The newest message of the peer, if there is one, or the one behind it.
                        let there = sent[1 - rank].last().copied();
                        let seq = sent[1 - rank].len() as u64;
                        if let Some((posted, n)) = there {
                            let mut out = vec![0f32; n];
                            ends[rank].get(1 - rank, 0, seq, &mut out, FOREVER).unwrap();
                            assert!(out.iter().all(|&v| v == seq as f32));
                            assert!(fabric.now(rank) >= posted + wire.payload_ps(4 * n as u64) + wire.base_ps, "seed {seed}");
                        }
                        let (clock, budget) = (fabric.now(rank), rng.below(5_000));
                        assert!(ends[rank].get(1 - rank, 0, seq + 1, &mut [], Duration::from_nanos(budget)).is_err());
                        assert_eq!(fabric.now(rank), clock + 1_000 * budget, "seed {seed}: a wait in vain costs its budget");
                    }
                }
                assert!(fabric.now(rank) >= clock && fabric.waited(rank) - waited <= fabric.now(rank) - clock, "seed {seed}");
            }
        }
    }
}

//! The transport seam and its in-process stand-in (ADR-009 "Decision details: exchange").
//!
//! An exchange is two writes into memory the receiver owns: the payload, then a sequence
//! number in a flag word. The receiver spins on the flag. On the device the flag is written by
//! the peer's network adapter and read with `ld.acquire.sys`; here it is an `AtomicU64` written
//! with `Release` and read with `Acquire`, and the payload words are plain relaxed stores
//! that the flag orders, exactly as the RDMA WRITE of the data precedes the WRITE of the flag
//! on one reliable queue pair.
use crate::TpError;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What a rank needs from the link.
pub trait Transport: Send + Sync {
    /// This rank, `0..world`. Rank 0 is the leader: it holds the HTTP server and the prefix cache.
    fn rank(&self) -> usize;
    /// Number of ranks.
    fn world(&self) -> usize;
    /// Writes `payload` into mailbox `channel` of rank `dst`, then raises its flag to `seq`.
    /// `seq` must grow on every use of a mailbox; it is never 0.
    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError>;
    /// Spins until the mailbox `channel` filled by rank `src` carries `seq`, then copies it into
    /// `out`. Ends with [`TpError::Timeout`] after `timeout` and with [`TpError::Aborted`] as
    /// soon as the abort flag is up.
    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError>;
    /// The newest complete content of a mailbox and its sequence number, without waiting. Works
    /// after an abort: the memory is local.
    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64>;
    /// Raises the sticky abort flag in every rank's memory.
    fn abort(&self);
    fn is_aborted(&self) -> bool;
}

/// A world of one rank: TP = 1. There is nobody to exchange with.
#[derive(Debug, Default, Clone, Copy)]
pub struct Loopback;

impl Transport for Loopback {
    fn rank(&self) -> usize {
        0
    }
    fn world(&self) -> usize {
        1
    }
    fn put(&self, dst: usize, _: usize, _: u64, _: &[f32]) -> Result<(), TpError> {
        Err(TpError::Unavailable(format!("rank {dst} does not exist in a world of one")))
    }
    fn get(&self, src: usize, _: usize, _: u64, _: &mut [f32], _: Duration) -> Result<(), TpError> {
        Err(TpError::Unavailable(format!("rank {src} does not exist in a world of one")))
    }
    fn peek(&self, _: usize, _: usize, _: &mut Vec<f32>) -> Option<u64> {
        None
    }
    fn abort(&self) {}
    fn is_aborted(&self) -> bool {
        false
    }
}

/// The link model of the mock fabric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Link {
    /// Time between a put and the moment the receiver can see its flag.
    pub latency: Duration,
}

struct Mailbox {
    seq: AtomicU64,
    visible_at_ns: AtomicU64,
    len: AtomicUsize,
    words: Box<[AtomicU32]>,
}

/// The registered memory of every rank and the link between them, in one process.
pub struct Fabric {
    world: usize,
    channels: usize,
    boxes: Vec<Mailbox>,
    abort: AtomicBool,
    dead: Vec<AtomicBool>,
    epoch: Instant,
    link: Link,
    puts: AtomicU64,
    bytes: AtomicU64,
}

impl Fabric {
    /// A fabric of `world` ranks; every ordered pair of ranks gets `channels` mailboxes of `capacity` values.
    pub fn new(world: usize, channels: usize, capacity: usize, link: Link) -> Arc<Self> {
        assert!(world >= 1 && channels >= 1);
        let mailbox = || Mailbox {
            seq: AtomicU64::new(0),
            visible_at_ns: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            words: (0..capacity).map(|_| AtomicU32::new(0)).collect(),
        };
        Arc::new(Fabric {
            world,
            channels,
            boxes: (0..world * world * channels).map(|_| mailbox()).collect(),
            abort: AtomicBool::new(false),
            dead: (0..world).map(|_| AtomicBool::new(false)).collect(),
            epoch: Instant::now(),
            link,
            puts: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        })
    }

    /// The endpoint of one rank.
    pub fn endpoint(self: &Arc<Self>, rank: usize) -> MockEndpoint {
        assert!(rank < self.world);
        MockEndpoint { fabric: Arc::clone(self), rank }
    }

    /// From now on nothing rank `rank` puts arrives: its link is down or its process is gone.
    pub fn kill(&self, rank: usize) {
        self.dead[rank].store(true, Ordering::Release);
    }

    /// Messages delivered so far.
    pub fn puts(&self) -> u64 {
        self.puts.load(Ordering::Relaxed)
    }

    /// Payload bytes delivered so far.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    fn mailbox(&self, dst: usize, src: usize, channel: usize) -> Result<&Mailbox, TpError> {
        if dst >= self.world || src >= self.world || channel >= self.channels || dst == src {
            return Err(TpError::Protocol(format!("no mailbox for rank {src} to rank {dst}, channel {channel}")));
        }
        Ok(&self.boxes[(dst * self.world + src) * self.channels + channel])
    }

    fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }
}

/// One rank's view of a [`Fabric`].
#[derive(Clone)]
pub struct MockEndpoint {
    fabric: Arc<Fabric>,
    rank: usize,
}

impl Transport for MockEndpoint {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world(&self) -> usize {
        self.fabric.world
    }

    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        let f = &self.fabric;
        if f.abort.load(Ordering::Acquire) {
            return Err(TpError::Aborted);
        }
        let mailbox = f.mailbox(dst, self.rank, channel)?;
        if payload.len() > mailbox.words.len() {
            return Err(TpError::Protocol(format!("{} values into a mailbox of {}", payload.len(), mailbox.words.len())));
        }
        if seq == 0 || seq <= mailbox.seq.load(Ordering::Relaxed) {
            return Err(TpError::Protocol(format!("sequence {seq} does not advance channel {channel} to rank {dst}")));
        }
        if f.dead[self.rank].load(Ordering::Acquire) {
            // The sender cannot tell: the write was posted and went nowhere.
            return Ok(());
        }
        for (word, value) in mailbox.words.iter().zip(payload.iter()) {
            word.store(value.to_bits(), Ordering::Relaxed);
        }
        mailbox.len.store(payload.len(), Ordering::Relaxed);
        mailbox.visible_at_ns.store(f.now_ns() + f.link.latency.as_nanos() as u64, Ordering::Relaxed);
        // The flag goes last and publishes everything above.
        mailbox.seq.store(seq, Ordering::Release);
        f.puts.fetch_add(1, Ordering::Relaxed);
        f.bytes.fetch_add(4 * payload.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let f = &self.fabric;
        let mailbox = f.mailbox(self.rank, src, channel)?;
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if f.abort.load(Ordering::Acquire) {
                return Err(TpError::Aborted);
            }
            let seen = mailbox.seq.load(Ordering::Acquire);
            if seen > seq {
                return Err(TpError::Protocol(format!("channel {channel} from rank {src} is at {seen}, past {seq}")));
            }
            if seen == seq && f.now_ns() >= mailbox.visible_at_ns.load(Ordering::Relaxed) {
                break;
            }
            let waited = start.elapsed();
            if waited >= timeout {
                return Err(TpError::Timeout { src, channel, seq, waited });
            }
            spins += 1;
            if spins % 64 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        if mailbox.len.load(Ordering::Relaxed) != out.len() {
            return Err(TpError::Protocol(format!("channel {channel} holds {} values, {} expected", mailbox.len.load(Ordering::Relaxed), out.len())));
        }
        for (value, word) in out.iter_mut().zip(mailbox.words.iter()) {
            *value = f32::from_bits(word.load(Ordering::Relaxed));
        }
        // The producer may not reuse a mailbox before its consumer is done with it (see
        // `allreduce`): a flag that moved during the copy means the copy is torn.
        let after = mailbox.seq.load(Ordering::Acquire);
        if after != seq {
            return Err(TpError::Protocol(format!("channel {channel} from rank {src} moved from {seq} to {after} while it was read")));
        }
        Ok(())
    }

    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        let f = &self.fabric;
        let mailbox = f.mailbox(self.rank, src, channel).ok()?;
        let seq = mailbox.seq.load(Ordering::Acquire);
        if seq == 0 || f.now_ns() < mailbox.visible_at_ns.load(Ordering::Relaxed) {
            return None;
        }
        out.clear();
        out.extend(mailbox.words[..mailbox.len.load(Ordering::Relaxed)].iter().map(|w| f32::from_bits(w.load(Ordering::Relaxed))));
        Some(seq)
    }

    fn abort(&self) {
        self.fabric.abort.store(true, Ordering::Release);
    }

    fn is_aborted(&self) -> bool {
        self.fabric.abort.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAIT: Duration = Duration::from_secs(10);
    const NO_DELAY: Link = Link { latency: Duration::ZERO };

    #[test]
    fn a_put_is_seen_by_the_peer_and_only_at_its_sequence_number() {
        let fabric = Fabric::new(2, 2, 4, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        a.put(1, 0, 1, &[1.0, 2.0, 3.0]).unwrap();
        let mut out = [0f32; 3];
        b.get(0, 0, 1, &mut out, WAIT).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0]);
        assert_eq!((fabric.puts(), fabric.bytes()), (1, 12));
        // The other channel and the other direction are untouched.
        assert!(matches!(b.get(0, 1, 1, &mut out, Duration::from_millis(5)), Err(TpError::Timeout { .. })));
        assert!(matches!(a.get(1, 0, 1, &mut out, Duration::from_millis(5)), Err(TpError::Timeout { .. })));
        // A consumer that waits for a number the producer has passed is told so.
        a.put(1, 0, 2, &[4.0, 5.0, 6.0]).unwrap();
        assert!(matches!(b.get(0, 0, 1, &mut out, WAIT), Err(TpError::Protocol(_))));
        b.get(0, 0, 2, &mut out, WAIT).unwrap();
        assert_eq!(out, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn the_protocol_is_checked() {
        let fabric = Fabric::new(2, 1, 2, NO_DELAY);
        let a = fabric.endpoint(0);
        assert!(matches!(a.put(1, 0, 0, &[1.0]), Err(TpError::Protocol(_))), "sequence 0 means nothing was published");
        a.put(1, 0, 5, &[1.0]).unwrap();
        assert!(matches!(a.put(1, 0, 5, &[1.0]), Err(TpError::Protocol(_))), "a sequence number is used once");
        assert!(matches!(a.put(1, 0, 6, &[1.0, 2.0, 3.0]), Err(TpError::Protocol(_))), "larger than the mailbox");
        assert!(matches!(a.put(0, 0, 6, &[1.0]), Err(TpError::Protocol(_))), "no mailbox to oneself");
        assert!(matches!(a.put(2, 0, 6, &[1.0]), Err(TpError::Protocol(_))));
        let mut wrong = [0f32; 2];
        assert!(matches!(fabric.endpoint(1).get(0, 0, 5, &mut wrong, WAIT), Err(TpError::Protocol(_))), "size mismatch");
        assert!(matches!(Loopback.put(1, 0, 1, &[1.0]), Err(TpError::Unavailable(_))));
    }

    #[test]
    fn latency_hides_a_message_until_it_arrives() {
        let fabric = Fabric::new(2, 1, 1, Link { latency: Duration::from_millis(30) });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        let start = Instant::now();
        a.put(1, 0, 1, &[7.0]).unwrap();
        let mut seen = Vec::new();
        assert_eq!(b.peek(0, 0, &mut seen), None, "posted, not yet delivered");
        let mut out = [0f32; 1];
        b.get(0, 0, 1, &mut out, WAIT).unwrap();
        assert!(start.elapsed() >= Duration::from_millis(30));
        assert_eq!(b.peek(0, 0, &mut seen), Some(1));
        assert_eq!(seen, [7.0]);
    }

    #[test]
    fn abort_ends_a_wait_from_another_thread_and_a_dead_rank_delivers_nothing() {
        let fabric = Fabric::new(2, 1, 1, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let mut out = [0f32; 1];
                b.get(0, 0, 1, &mut out, WAIT)
            });
            std::thread::sleep(Duration::from_millis(20));
            a.abort();
            assert_eq!(waiter.join().unwrap(), Err(TpError::Aborted));
        });
        assert!(a.is_aborted() && b.is_aborted());
        assert_eq!(a.put(1, 0, 1, &[1.0]), Err(TpError::Aborted));

        let fabric = Fabric::new(2, 1, 1, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        fabric.kill(0);
        assert_eq!(a.put(1, 0, 1, &[1.0]), Ok(()), "the sender cannot tell");
        let mut out = [0f32; 1];
        assert!(matches!(b.get(0, 0, 1, &mut out, Duration::from_millis(10)), Err(TpError::Timeout { .. })));
        assert_eq!(fabric.puts(), 0);
    }
}

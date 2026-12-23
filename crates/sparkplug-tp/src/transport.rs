//! The transport seam and its in-process stand-in (ADR-009 "Decision details: exchange").
//!
//! An exchange is two writes into memory the receiver owns: the payload, then a sequence
//! number in a flag word. The receiver spins on the flag. On the device the flag is written by
//! the peer's network adapter and read with `ld.acquire.sys`; here it is an `AtomicU64` written
//! with `Release` and read with `Acquire`, and the payload words are plain relaxed stores
//! that the flag orders, exactly as the RDMA WRITE of the data precedes the WRITE of the flag
//! on one reliable queue pair.
use crate::TpError;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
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
    /// soon as the abort flag is up. No message carries 0, so a wait for it is refused.
    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError>;
    /// The newest complete content of a mailbox and its sequence number, without waiting. Works
    /// after an abort: the memory is local.
    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64>;
    /// Raises the sticky abort flag in every rank's memory.
    fn abort(&self);
    fn is_aborted(&self) -> bool;
}

/// Refuses a wait for sequence number 0: it is the flag of a mailbox that was never filled, and a
/// reader that asked for it would be given an empty message that nobody sent.
pub(crate) fn a_message(src: usize, channel: usize, seq: u64) -> Result<(), TpError> {
    if seq == 0 {
        return Err(TpError::Protocol(format!("channel {channel} from rank {src}: no message has sequence number 0")));
    }
    Ok(())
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

/// One buffer, which a put overwrites: readers find out with `begun` whether it did so under them.
struct Mailbox {
    /// The flag: the newest message that is complete.
    seq: AtomicU64,
    /// The newest message that was begun. While it is another than `seq`, or has become another during
    /// a copy, the words are those of two messages.
    begun: AtomicU64,
    visible_at_ns: AtomicU64,
    len: AtomicUsize,
    words: Box<[AtomicU32]>,
}

impl Mailbox {
    /// The newest message that was begun, as of the end of what this thread has copied: if that is
    /// still the one it copied, the copy is whole.
    fn begun_since(&self) -> u64 {
        // Pairs with the fence in `put`: whoever has read a word of a message sees that it was begun.
        fence(Ordering::Acquire);
        self.begun.load(Ordering::Relaxed)
    }
}

/// The registered memory of every rank and the link between them, in one process.
pub struct Fabric {
    world: usize,
    channels: usize,
    boxes: Vec<Mailbox>,
    /// One in the memory of every rank.
    abort: Vec<AtomicBool>,
    dead: Vec<AtomicBool>,
    severed: AtomicBool,
    epoch: Instant,
    link: Link,
    puts: AtomicU64,
    bytes: AtomicU64,
}

impl Fabric {
    /// A fabric of `world` ranks; every ordered pair of ranks gets `channels` mailboxes of `capacity` values.
    pub fn new(world: usize, channels: usize, capacity: usize, link: Link) -> Arc<Self> {
        assert!(world >= 1 && channels >= 1);
        let flags = || (0..world).map(|_| AtomicBool::new(false)).collect();
        let mailbox = || Mailbox {
            seq: AtomicU64::new(0),
            begun: AtomicU64::new(0),
            visible_at_ns: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            words: (0..capacity).map(|_| AtomicU32::new(0)).collect(),
        };
        Arc::new(Fabric {
            world,
            channels,
            boxes: (0..world * world * channels).map(|_| mailbox()).collect(),
            abort: flags(),
            dead: flags(),
            severed: AtomicBool::new(false),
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

    /// From now on nothing of rank `rank` arrives, an abort neither: its link is down or its process is gone.
    pub fn kill(&self, rank: usize) {
        self.dead[rank].store(true, Ordering::Release);
    }

    /// Cuts the link, and every rank knows, as after `TcpTransport::sever`: puts fail, a wait for what
    /// has not arrived ends with [`TpError::Unavailable`], and what arrived stays readable. An abort
    /// stays with the rank that raises it.
    pub fn sever(&self) {
        self.severed.store(true, Ordering::Release);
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

    fn cut(&self) -> TpError {
        TpError::Unavailable("the link is cut".into())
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
        if self.is_aborted() {
            return Err(TpError::Aborted);
        }
        let mailbox = f.mailbox(dst, self.rank, channel)?;
        if payload.len() > mailbox.words.len() {
            return Err(TpError::Protocol(format!("{} values into a mailbox of {}", payload.len(), mailbox.words.len())));
        }
        if seq == 0 || seq <= mailbox.seq.load(Ordering::Relaxed) {
            return Err(TpError::Protocol(format!("sequence {seq} does not advance channel {channel} to rank {dst}")));
        }
        if f.severed.load(Ordering::Acquire) {
            return Err(f.cut());
        }
        if f.dead[self.rank].load(Ordering::Acquire) {
            // The sender cannot tell: the write was posted and went nowhere.
            return Ok(());
        }
        mailbox.begun.store(seq, Ordering::Relaxed);
        fence(Ordering::Release);
        for (word, value) in mailbox.words.iter().zip(payload.iter()) {
            word.store(value.to_bits(), Ordering::Relaxed);
        }
        mailbox.len.store(payload.len(), Ordering::Relaxed);
        let latency = u64::try_from(f.link.latency.as_nanos()).unwrap_or(u64::MAX);
        mailbox.visible_at_ns.store(f.now_ns().saturating_add(latency), Ordering::Relaxed);
        // The flag goes last and publishes everything above.
        mailbox.seq.store(seq, Ordering::Release);
        f.puts.fetch_add(1, Ordering::Relaxed);
        f.bytes.fetch_add(4 * payload.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let f = &self.fabric;
        let mailbox = f.mailbox(self.rank, src, channel)?;
        a_message(src, channel, seq)?;
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if self.is_aborted() {
                return Err(TpError::Aborted);
            }
            // Before the flag: what was put before the cut is there after it.
            let severed = f.severed.load(Ordering::Acquire);
            let seen = mailbox.seq.load(Ordering::Acquire);
            if seen > seq {
                return Err(TpError::Protocol(format!("channel {channel} from rank {src} is at {seen}, past {seq}")));
            }
            if seen == seq && f.now_ns() >= mailbox.visible_at_ns.load(Ordering::Relaxed) {
                break;
            }
            if severed && seen < seq {
                return Err(f.cut());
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
        // `allreduce`): a message that was begun during the copy means the copy is torn.
        let after = mailbox.begun_since();
        if after != seq {
            return Err(TpError::Protocol(format!("channel {channel} from rank {src} moved from {seq} to {after} while it was read")));
        }
        Ok(())
    }

    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        let f = &self.fabric;
        let mailbox = f.mailbox(self.rank, src, channel).ok()?;
        loop {
            let seq = mailbox.seq.load(Ordering::Acquire);
            if seq == 0 {
                return None;
            }
            let there = f.now_ns() >= mailbox.visible_at_ns.load(Ordering::Relaxed);
            if there {
                out.clear();
                out.extend(mailbox.words[..mailbox.len.load(Ordering::Relaxed)].iter().map(|w| f32::from_bits(w.load(Ordering::Relaxed))));
            }
            if mailbox.begun_since() == seq {
                return there.then_some(seq);
            }
            // A put wrote over it meanwhile. That takes as long as a copy, and its message is the newest then.
            std::thread::yield_now();
        }
    }

    fn abort(&self) {
        let f = &self.fabric;
        let arrives = !f.severed.load(Ordering::Acquire) && !f.dead[self.rank].load(Ordering::Acquire);
        for (rank, flag) in f.abort.iter().enumerate() {
            if rank == self.rank || arrives {
                flag.store(true, Ordering::Release);
            }
        }
    }

    fn is_aborted(&self) -> bool {
        self.fabric.abort[self.rank].load(Ordering::Acquire)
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
        // Rank 1 has sent nothing: the flag is 0 and the length is 0, which is not an empty message.
        assert!(matches!(a.get(1, 0, 0, &mut [], WAIT), Err(TpError::Protocol(_))), "sequence 0 is not waited for either");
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
        a.abort();
        assert_eq!((a.is_aborted(), b.is_aborted()), (true, false), "nor an abort");
        b.abort();
        assert!(b.is_aborted());
    }

    #[test]
    fn a_severed_link_ends_every_wait_but_for_what_had_been_put() {
        let fabric = Fabric::new(2, 2, 1, Link { latency: Duration::from_millis(20) });
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        a.put(1, 0, 1, &[7.0]).unwrap();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| a.get(1, 0, 1, &mut [0.0], WAIT));
            fabric.sever();
            assert!(matches!(waiter.join().unwrap(), Err(TpError::Unavailable(_))));
        });
        assert!(matches!(a.put(1, 1, 1, &[1.0]), Err(TpError::Unavailable(_))));
        assert!(matches!(b.get(0, 1, 1, &mut [0.0], WAIT), Err(TpError::Unavailable(_))));
        // On its way when the link was cut, and still in time.
        let mut out = [0f32; 1];
        b.get(0, 0, 1, &mut out, WAIT).unwrap();
        assert_eq!(out, [7.0]);
        assert_eq!(b.peek(0, 0, &mut Vec::new()), Some(1));
        a.abort();
        assert_eq!((a.is_aborted(), b.is_aborted()), (true, false));
    }

    /// A mirror mailbox is written every so many steps and read once, at a moment the writer does not choose.
    #[test]
    fn peek_returns_the_newest_whole_message_while_messages_stream_in() {
        const VALUES: usize = 4_096;
        const MESSAGES: u64 = 3_000;
        let fabric = Fabric::new(2, 1, VALUES, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        std::thread::scope(|scope| {
            // Whole messages of one value, and of a length that goes with it.
            let length = |seq: u64| VALUES - (seq % 7) as usize;
            scope.spawn(move || (1..=MESSAGES).for_each(|seq| a.put(1, 0, seq, &vec![seq as f32; length(seq)]).unwrap()));
            let (mut last, mut peeks, mut out) = (0, 0u64, Vec::new());
            while last < MESSAGES {
                let Some(seq) = b.peek(0, 0, &mut out) else { continue };
                assert!(seq >= last, "message {seq} after {last}");
                assert_eq!(out.len(), length(seq), "message {seq}, peek {peeks}");
                let other = out.iter().find(|&&v| v != seq as f32);
                assert!(other.is_none(), "message {seq}, peek {peeks}: a value of message {other:?}");
                (last, peeks) = (seq, peeks + 1);
            }
        });
    }

    /// A put that has begun and not ended, held still: its message is neither read as the one before nor lost.
    #[test]
    fn a_message_that_is_written_over_is_not_read() {
        let fabric = Fabric::new(2, 1, 4, NO_DELAY);
        let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
        a.put(1, 0, 1, &[1.0; 4]).unwrap();
        let mailbox = fabric.mailbox(1, 0, 0).unwrap();
        mailbox.begun.store(2, Ordering::Relaxed);
        mailbox.words[0].store(2f32.to_bits(), Ordering::Relaxed);
        // Under the flag of message 1 are words of message 2.
        let torn = b.get(0, 0, 1, &mut [0.0; 4], WAIT);
        assert!(matches!(&torn, Err(TpError::Protocol(why)) if why.contains("moved from 1 to 2")), "{torn:?}");
        std::thread::scope(|scope| {
            let peeked = scope.spawn(|| {
                let mut out = Vec::new();
                (b.peek(0, 0, &mut out), out)
            });
            std::thread::sleep(Duration::from_millis(20));
            assert!(!peeked.is_finished(), "a mix of two messages");
            a.put(1, 0, 2, &[2.0; 3]).unwrap();
            assert_eq!(peeked.join().unwrap(), (Some(2), vec![2.0; 3]));
        });
    }

    #[test]
    fn a_link_of_endless_latency_delivers_nothing_and_overflows_nothing() {
        for latency in [Duration::MAX, Duration::from_nanos(u64::MAX)] {
            let fabric = Fabric::new(2, 1, 1, Link { latency });
            let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
            std::thread::sleep(Duration::from_millis(1));
            a.put(1, 0, 1, &[1.0]).unwrap();
            assert!(matches!(b.get(0, 0, 1, &mut [0.0], Duration::from_millis(2)), Err(TpError::Timeout { .. })), "{latency:?}");
            assert_eq!(b.peek(0, 0, &mut Vec::new()), None, "{latency:?}");
        }
    }
}

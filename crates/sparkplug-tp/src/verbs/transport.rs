//! [`RdmaTransport`]: the RDMA WRITE data plane of ADR-009 behind [`Transport`], for two ranks.
//!
//! - **Start.** Every rail is opened and proves itself by a write to its own window before a peer
//!   is involved. Then the ranks meet over TCP ([`TcpTransport`]: its handshake compares the
//!   caller's digest), compare their windows, swap the ends of their queue pairs, connect them,
//!   and greet each other with one write per rail. A transport that is returned has moved data
//!   both ways on every rail.
//! - **put** fills the mailbox's send area and rings its doorbell ([`super::window`]). The message
//!   and its flag are then posted by the caller itself ([`Posting::Direct`]) or by a pinned thread
//!   that watches the doorbells ([`Posting::Proxy`]). The second is what a CUDA kernel needs: it
//!   cannot call `ibv_post_send`, but it can store a doorbell with `st.release.sys`.
//! - **get** spins on the mailbox's flag and copies the message out of the receive area. Nothing
//!   acknowledges a message, as in the ADR: who writes a mailbox again before its reader is done
//!   breaks the protocol, and the reader is told so. [`crate::collective`] cannot do it.
//! - **A send area is free** once the adapter has completed the message in it. `put` waits for
//!   that; in lock-step use it is long done, since the peer has answered.
//! - **The end.** [`RdmaTransport::close`] waits for the adapter to complete what this rank has put,
//!   says goodbye and waits for the goodbye of the peer, so that neither is cut off. A plain drop
//!   waits for the adapter too, at most [`RdmaOptions::send_timeout`], and says goodbye without
//!   waiting for an answer: what this rank put arrives, what the peer still sends may not.
//! - **Faults.** A write that fails kills its queue pair. The rank then cuts the control
//!   connection, so the peer hears of it at once and not after its own timeout; waits on both
//!   sides end with [`TpError::Unavailable`], and what arrived stays readable. An abort goes both
//!   ways too: as a write into the peer's abort word, which its kernels watch, and as a frame on
//!   the control connection, for when the rail is what failed.
//!
//! The control connection carries nothing during a step.
use super::rail::{Persistence, Rail, RailEnd, RailSpec};
use super::window::{Descriptor, Layout, Taken, Window};
use super::Verbs;
use crate::tcp::wire::digest_of;
use crate::tcp::{pin_current_thread, Deadline, TcpOptions, TcpTransport};
use crate::transport::{a_message, Transport};
use crate::TpError;
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Rails a transport can use: the ConnectX-7 of a Spark shows up as at most four devices.
pub const MAX_RAILS: usize = 4;
/// How long a wait goes on after the peer is known to be gone: its last writes may still be on
/// their way from the adapter to memory.
const LAST_WRITES: Duration = Duration::from_millis(1);
/// Completion ids beyond any mailbox.
const GREETING: u64 = 1 << 32;
const ABORT: u64 = GREETING + 1;
/// Version of the exchange over the control connection.
const VERSION: u32 = 1;
const PREFIX: usize = 6;
const CONTROL_WORDS: usize = PREFIX + MAX_RAILS * RailEnd::WORDS;

/// Who posts a message once its doorbell has rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Posting {
    /// The thread that calls `put`: no hand-off, no thread. For host code and link measurements.
    /// Nobody watches the adapter between two calls: a rank learns that its last write failed by
    /// its next call, or by `close`, and a peer that waits for that write learns it no earlier.
    #[default]
    Direct,
    /// A thread that does nothing else, pinned to `cpu` if one is given: the proxy of ADR-009. It
    /// spins and costs a core. It sees a failed write at once, and the peer hears of it at once.
    /// It ends, and the core is free, when the session is over: after an abort, a failure, or
    /// the loss of the peer, which is then the failure that a `put` reports.
    Proxy { cpu: Option<usize> },
}

/// One mailbox per direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mailbox {
    /// FP32 values it holds.
    pub capacity: usize,
    /// Index into [`RdmaOptions::rails`]: the rail that carries it.
    pub rail: usize,
}

/// How a transport is built. Both ranks need the same mailboxes and as many rails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaOptions {
    pub rails: Vec<RailSpec>,
    pub mailboxes: Vec<Mailbox>,
    pub posting: Posting,
    pub persistence: Persistence,
    /// Bound of the meeting over TCP and of the greeting on the rails, each.
    pub connect_timeout: Duration,
    /// How long a `put` waits for the adapter to finish the message before in the same mailbox, and a
    /// drop for the adapter to finish what was put.
    pub send_timeout: Duration,
    /// Compared in the handshake: payload hash, engine version, kernel build and plan digest.
    pub digest: [u8; 32],
}

impl RdmaOptions {
    /// Mailboxes of the given capacities, all on one rail; the caller posts; 16.8 ms for an
    /// acknowledgement and 7 more attempts; 10 s to connect; 10 s per send; a zero digest.
    pub fn new(rail: RailSpec, capacities: &[usize]) -> RdmaOptions {
        RdmaOptions {
            rails: vec![rail],
            mailboxes: capacities.iter().map(|&capacity| Mailbox { capacity, rail: 0 }).collect(),
            posting: Posting::Direct,
            persistence: Persistence { ack_timeout: 12, retries: 7 },
            connect_timeout: Duration::from_secs(10),
            send_timeout: Duration::from_secs(10),
            digest: [0; 32],
        }
    }

    fn layout(&self) -> Result<Layout, TpError> {
        let protocol = |why: String| Err(TpError::Protocol(why));
        if self.rails.is_empty() || self.rails.len() > MAX_RAILS {
            return protocol(format!("{} rails, not 1 to {MAX_RAILS}", self.rails.len()));
        }
        if self.mailboxes.is_empty() || self.mailboxes.len() as u64 >= GREETING {
            return protocol(format!("{} mailboxes", self.mailboxes.len()));
        }
        if let Some((m, b)) = self.mailboxes.iter().enumerate().find(|(_, b)| b.rail >= self.rails.len()) {
            return protocol(format!("mailbox {m} is on rail {} of {}", b.rail, self.rails.len()));
        }
        let Persistence { ack_timeout, retries } = self.persistence;
        if !(1..=31).contains(&ack_timeout) || retries > 7 {
            return protocol(format!("acknowledgement timeout {ack_timeout}, not 1 to 31, or {retries} retries, not 0 to 7"));
        }
        let capacities: Vec<usize> = self.mailboxes.iter().map(|b| b.capacity).collect();
        Layout::new(&capacities, self.rails.len())
            .filter(|_| capacities.iter().all(|&c| u32::try_from(Layout::message_bytes(c)).is_ok()))
            .ok_or_else(|| TpError::Protocol("a mailbox is larger than one RDMA WRITE".into()))
    }

    /// What both ranks must have in common beside the digest.
    fn fingerprint(&self) -> u64 {
        let words: Vec<u8> = self.mailboxes.iter().flat_map(|b| [b.capacity as u64, b.rail as u64]).flat_map(u64::to_le_bytes).collect();
        u64::from_le_bytes(digest_of(&[&words])[..8].try_into().expect("8 bytes"))
    }
}

/// The state of a rail that its lock guards: the queue pair, and what was posted on it.
struct Lane {
    rail: Rail,
    /// The mailboxes it carries.
    mailboxes: Vec<usize>,
    /// Per mailbox of the window, the newest message posted; only this rail's entries move.
    posted: Vec<u64>,
    /// The peer's adapter has acknowledged the greeting of this rank.
    greeted: bool,
}

/// The sending side of a mailbox.
struct Outgoing {
    /// The newest message put; the lock is held for the length of a `put`.
    last: Mutex<u64>,
    /// The newest message the adapter has completed: up to here the send area is free.
    done: AtomicU64,
}

/// What the callers and the proxy share.
struct Shared {
    rank: usize,
    options: RdmaOptions,
    // Before the window: an adapter must have let go of the memory before it is unmapped.
    lanes: Vec<Mutex<Lane>>,
    window: Window,
    outgoing: Vec<Outgoing>,
    control: TcpTransport,
    failure: OnceLock<String>,
    /// When the peer or a rail was first found gone.
    lost_at: OnceLock<Instant>,
    closing: AtomicBool,
    abort_sent: AtomicBool,
    puts: AtomicU64,
    bytes: AtomicU64,
}

/// One rank's end of an RDMA link between two. Dropped, it still sends what was put: see `drop`.
pub struct RdmaTransport {
    // Taken by `drop` once the last message is out.
    proxy: Option<Proxy>,
    shared: Arc<Shared>,
}

impl std::fmt::Debug for RdmaTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RdmaTransport").field("rank", &self.shared.rank).field("options", &self.shared.options).field("failure", &self.shared.failure).finish()
    }
}

struct Proxy {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.shared.closing.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic of another thread must not turn into a second failure here.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn unavailable(why: impl Into<String>) -> TpError {
    TpError::Unavailable(why.into())
}

/// Turns of a spinning wait before it gives the rest of its time slice away.
const SPINS_PER_YIELD: u32 = 256;

/// One turn of a spinning wait: mostly a pause, now and then the rest of the time slice.
fn pause(spins: &mut u32) {
    *spins = spins.wrapping_add(1);
    if *spins % SPINS_PER_YIELD == 0 {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

impl Shared {
    fn peer(&self) -> usize {
        1 - self.rank
    }

    /// The first failure counts. The peer learns of it by losing the control connection.
    fn fail(&self, why: String) -> TpError {
        let first = self.failure.get_or_init(|| why).clone();
        self.lost_at.get_or_init(Instant::now);
        self.control.sever();
        unavailable(first)
    }

    /// Whether anyone raised the abort flag. The abort word is what the kernels of this rank
    /// watch: an abort that came over the control connection is passed on to it.
    fn aborted(&self) -> bool {
        let word = self.window.word(self.window.layout().abort());
        if word.load(Ordering::Acquire) != 0 {
            return true;
        }
        let told = self.control.is_aborted();
        if told {
            word.store(1, Ordering::Release);
        }
        told
    }

    /// Why nothing more will come from the peer, once its last writes have had time to land. A
    /// goodbye counts.
    fn lost(&self) -> Option<TpError> {
        let error = match self.failure.get() {
            Some(why) => unavailable(why.clone()),
            None => self.control.ended(self.peer())?,
        };
        (self.lost_at.get_or_init(Instant::now).elapsed() >= LAST_WRITES).then_some(error)
    }

    /// Posts the message whose doorbell rang on mailbox `m`, if there is a new one and the
    /// adapter is done with the one before. Whether it posted.
    fn serve(&self, lane: &mut Lane, m: usize) -> Result<bool, TpError> {
        let before = lane.posted[m];
        // The doorbell alone: it is all that an idle mailbox costs the proxy on every round.
        if self.window.rung(m) == before || self.outgoing[m].done.load(Ordering::Acquire) != before {
            return Ok(false);
        }
        let Descriptor { seq, values } = self.window.announced(m);
        if seq < before || values > self.options.mailboxes[m].capacity as u64 {
            return Err(self.fail(format!("mailbox {m} announces message {seq} of {values} values after message {before}")));
        }
        lane.rail.post_message(&self.window, m, seq, values as usize).map_err(|e| self.fail(format!("{}: {e}", lane.rail.name())))?;
        lane.posted[m] = seq;
        Ok(true)
    }

    /// Takes completions: they free send areas or report the failure of the rail.
    fn reap(&self, lane: &mut Lane) -> Result<bool, TpError> {
        let Lane { rail, posted, greeted, .. } = lane;
        let result = rail.poll(|id| match id {
            GREETING => *greeted = true,
            ABORT => {}
            m => self.outgoing[m as usize].done.store(posted[m as usize], Ordering::Release),
        });
        result.map(|n| n > 0).map_err(|e| self.fail(format!("{}: {e}", rail.name())))
    }

    /// Takes the completions of every rail that no other thread is busy with, when the callers
    /// do the posting; otherwise the proxy does.
    fn reap_all(&self) {
        if self.options.posting == Posting::Direct && self.failure.get().is_none() {
            for lane in &self.lanes {
                let mut lane = match lane.try_lock() {
                    Ok(lane) => lane,
                    Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                    Err(TryLockError::WouldBlock) => continue,
                };
                let _ = self.reap(&mut lane);
            }
        }
    }

    /// Waits until the adapter is done with message `seq`, the last of mailbox `m`. A peer that has
    /// said goodbye keeps its window until this rank has too, so the message still arrives.
    fn wait_sent(&self, m: usize, seq: u64, timeout: Duration) -> Result<(), TpError> {
        let (start, mut spins) = (Instant::now(), 0);
        while self.outgoing[m].done.load(Ordering::Acquire) < seq {
            self.reap_all();
            // What was taken from the adapter just now counts, whatever the clock says: a wait without time is a poll.
            if self.outgoing[m].done.load(Ordering::Acquire) >= seq {
                break;
            }
            if self.aborted() {
                return Err(TpError::Aborted);
            }
            if let Some(why) = self.failure.get() {
                return Err(unavailable(why.clone()));
            }
            if let Some(e) = self.control.gone(self.peer()) {
                return Err(e);
            }
            if start.elapsed() >= timeout {
                return Err(unavailable(format!("the adapter has not completed message {seq} of mailbox {m} within {timeout:?}")));
            }
            pause(&mut spins);
        }
        Ok(())
    }

    /// Waits, at most `timeout` in all, until the adapter is done with the newest message of every
    /// mailbox: one that was put, or one whose doorbell a kernel rang.
    fn flush(&self, timeout: Duration) -> Result<(), TpError> {
        let deadline = Deadline::after(timeout);
        (0..self.outgoing.len()).try_for_each(|m| self.wait_sent(m, self.window.rung(m), deadline.left().unwrap_or_default()))
    }

    fn mailbox(&self, src: usize, dst: usize, m: usize) -> Result<Mailbox, TpError> {
        let ours = (src, dst) == (self.rank, self.peer()) || (src, dst) == (self.peer(), self.rank);
        match self.options.mailboxes.get(m) {
            Some(&mailbox) if ours => Ok(mailbox),
            _ => Err(TpError::Protocol(format!("no mailbox for rank {src} to rank {dst}, channel {m}"))),
        }
    }
}

/// The thread of [`Posting::Proxy`]: posts what the doorbells announce, reaps completions, and
/// passes an abort on to the window. After an abort or a failure nothing is posted any more: it
/// ends and gives its core back. The loss of the peer is such a failure. No write tells of it
/// while no doorbell rings, so the proxy looks at the control connection whenever an idle round
/// gives its time slice away: a peer whose connection is lost, or that said goodbye and then let
/// go of its end, has no window left to write into. One that said goodbye and waits in `close`
/// has, and is posted to as before.
fn run_proxy(shared: &Shared, cpu: Option<usize>) {
    if let Some(cpu) = cpu {
        // Pinning is a request: on failure the thread runs where the scheduler puts it.
        let _ = pin_current_thread(cpu);
    }
    let mut spins = 0;
    while !shared.closing.load(Ordering::Acquire) && shared.failure.get().is_none() && !shared.aborted() {
        let mut busy = false;
        for lane in &shared.lanes {
            let mut lane = lock(lane);
            for i in 0..lane.mailboxes.len() {
                let m = lane.mailboxes[i];
                // An error ends the loop through `failure`.
                busy |= shared.serve(&mut lane, m).unwrap_or(false);
            }
            busy |= shared.reap(&mut lane).unwrap_or(false);
        }
        if !busy {
            pause(&mut spins);
            if spins % SPINS_PER_YIELD == 0 {
                if let Some(TpError::Unavailable(why) | TpError::Protocol(why)) = shared.control.left(shared.peer()) {
                    // Ends the loop, and the puts that nobody would post.
                    shared.fail(why);
                }
            }
        }
    }
}

impl RdmaTransport {
    /// Rank 0: waits for rank 1 on `listener`.
    pub fn leader(verbs: &Verbs, listener: &TcpListener, options: &RdmaOptions) -> Result<RdmaTransport, TpError> {
        Self::establish(0, verbs, options, |control| TcpTransport::leader(listener, control))
    }

    /// Rank 0, for a caller that can tell when rank 1 will not come: `gone` ends the wait for it on
    /// `listener`, as in [`TcpTransport::establish_unless`]. The rails of this rank are opened first
    /// all the same, so what they lack is said before anything of rank 1.
    pub fn leader_unless(
        verbs: &Verbs,
        listener: &TcpListener,
        options: &RdmaOptions,
        gone: &mut dyn FnMut() -> Option<String>,
    ) -> Result<RdmaTransport, TpError> {
        Self::establish(0, verbs, options, |control| TcpTransport::leader_unless(listener, control, gone))
    }

    /// Rank 1: dials rank 0's control address.
    pub fn follower(verbs: &Verbs, leader: SocketAddr, options: &RdmaOptions) -> Result<RdmaTransport, TpError> {
        Self::establish(1, verbs, options, |control| TcpTransport::follower(leader, control))
    }

    fn establish(
        rank: usize,
        verbs: &Verbs,
        options: &RdmaOptions,
        meet: impl FnOnce(&TcpOptions) -> Result<TcpTransport, TpError>,
    ) -> Result<RdmaTransport, TpError> {
        let layout = options.layout()?;
        let window = Window::new(layout).map_err(|e| unavailable(format!("memory for the exchange window: {e}")))?;
        let mut rails = Vec::new();
        for (index, spec) in options.rails.iter().enumerate() {
            let mailboxes = options.mailboxes.iter().filter(|b| b.rail == index).count();
            rails.push(Rail::open(verbs, spec, &window, mailboxes).map_err(|e| unavailable(format!("rail {index}: {e}")))?);
        }

        let control = meet(&TcpOptions {
            connect_timeout: options.connect_timeout,
            send_timeout: options.send_timeout,
            digest: options.digest,
            // A rank that is slow to open its rails or to connect them is waited for, not watched.
            spin: Duration::ZERO,
            ..TcpOptions::new(2, CONTROL_WORDS)
        })?;
        let theirs = swap_ends(&control, options, &window, &rails)?;
        for (rail, end) in rails.iter_mut().zip(&theirs) {
            rail.connect(verbs, &window, end, options.persistence).map_err(unavailable)?;
        }
        // The peer drops what arrives before its queue pairs are ready to receive.
        swap(&control, 1, &[0.0], options.connect_timeout)?;

        let lane = |(index, rail)| {
            let mailboxes = (0..options.mailboxes.len()).filter(|&m| options.mailboxes[m].rail == index).collect();
            Mutex::new(Lane { rail, mailboxes, posted: vec![0; options.mailboxes.len()], greeted: false })
        };
        let lanes = rails.into_iter().enumerate().map(lane).collect();
        let outgoing = options.mailboxes.iter().map(|_| Outgoing { last: Mutex::new(0), done: AtomicU64::new(0) }).collect();
        let shared = Arc::new(Shared {
            rank,
            options: options.clone(),
            lanes,
            window,
            outgoing,
            control,
            failure: OnceLock::new(),
            lost_at: OnceLock::new(),
            closing: AtomicBool::new(false),
            abort_sent: AtomicBool::new(false),
            puts: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        });
        greet(&shared)?;

        let proxy = match options.posting {
            Posting::Direct => None,
            Posting::Proxy { cpu } => {
                let theirs = Arc::clone(&shared);
                let thread = std::thread::Builder::new()
                    .name("sparkplug-tp-proxy".into())
                    .spawn(move || run_proxy(&theirs, cpu))
                    .map_err(|e| unavailable(format!("the proxy thread: {e}")))?;
                Some(Proxy { shared: Arc::clone(&shared), thread: Some(thread) })
            }
        };
        Ok(RdmaTransport { proxy, shared })
    }

    pub fn options(&self) -> &RdmaOptions {
        &self.shared.options
    }

    /// The exchange window of this rank: what the CUDA backend registers with
    /// `cudaHostRegister`. With [`Posting::Proxy`] whoever fills a send area and rings its
    /// doorbell has sent a message, without a call into this type; a mailbox is driven either
    /// this way or with [`Transport::put`], not both.
    pub fn window(&self) -> &Window {
        &self.shared.window
    }

    /// Messages put so far.
    pub fn puts(&self) -> u64 {
        self.shared.puts.load(Ordering::Relaxed)
    }

    /// Payload bytes put so far.
    pub fn bytes_sent(&self) -> u64 {
        self.shared.bytes.load(Ordering::Relaxed)
    }

    /// Cuts the link now, as a dead process would: waits on both sides end with
    /// [`TpError::Unavailable`], puts fail, and what arrived stays readable.
    pub fn sever(&self) {
        self.shared.fail("this rank severed its link".into());
    }

    /// Ends the session in order: waits, at most `timeout`, until the adapter has completed every
    /// message of this rank and the peer has said the same of its own. The window stays
    /// registered until then, so no late write of the peer fails.
    pub fn close(self, timeout: Duration) -> Result<(), TpError> {
        let deadline = Deadline::after(timeout);
        let left = || deadline.left().unwrap_or_default();
        let sent = self.shared.flush(timeout);
        // The drop does not wait a second time for what this wait did not get.
        self.shared.closing.store(true, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        drop(self);
        let shared = Arc::into_inner(shared).expect("the proxy held the only other reference");
        let ended = shared.control.close(left());
        // An aborted session has nothing left to deliver.
        match sent {
            Err(e) if e != TpError::Aborted => Err(e),
            _ => ended,
        }
    }
}

impl Drop for RdmaTransport {
    /// A `put` that returned `Ok` has sent its message, whatever comes after it: so the drop waits
    /// until the adapter has completed every message of this rank, as [`RdmaTransport::close`] does.
    /// Without the wait the proxy would be stopped before it had seen the last doorbells, and the
    /// queue pairs destroyed under the writes that the adapter still held, while the control
    /// connection said goodbye all the same. The wait is that of a `put` for its send area, at most
    /// [`RdmaOptions::send_timeout`], and ends at once after an abort, a failure or the loss of the
    /// peer. Then the fields go: the proxy, the rails, the window, and the control connection with
    /// its goodbye.
    fn drop(&mut self) {
        if !self.shared.closing.load(Ordering::Acquire) {
            let _ = self.shared.flush(self.shared.options.send_timeout);
        }
        // Here and not with the fields, so that the thread is gone before anything that it uses.
        drop(self.proxy.take());
    }
}

/// Sends `words` to the peer over mailbox `step` of the control connection and returns what it
/// sent. Each step has a mailbox of its own: a rank that has what it waited for goes on to the next
/// step while the peer may not have read the message of this one.
fn swap(control: &TcpTransport, step: usize, words: &[f32], timeout: Duration) -> Result<Vec<f32>, TpError> {
    let peer = 1 - control.rank();
    control.put(peer, step, 1, words)?;
    let mut theirs = vec![0f32; words.len()];
    control.get(peer, step, 1, &mut theirs, timeout)?;
    Ok(theirs)
}

/// Compares the windows of the two ranks and swaps the ends of their rails.
fn swap_ends(control: &TcpTransport, options: &RdmaOptions, window: &Window, rails: &[Rail]) -> Result<Vec<RailEnd>, TpError> {
    let (fingerprint, bytes) = (options.fingerprint(), window.layout().bytes());
    let mut ours = vec![VERSION, rails.len() as u32, options.mailboxes.len() as u32, (bytes >> 12) as u32, fingerprint as u32, (fingerprint >> 32) as u32];
    ours.extend(rails.iter().flat_map(|rail| rail.end().encode()));
    ours.resize(CONTROL_WORDS, 0);
    // The control connection carries FP32 values; these are bit patterns.
    let sent: Vec<f32> = ours.iter().map(|&w| f32::from_bits(w)).collect();
    let theirs: Vec<u32> = swap(control, 0, &sent, options.connect_timeout)?.into_iter().map(f32::to_bits).collect();
    if theirs[..PREFIX] != ours[..PREFIX] {
        let say = |w: &[u32]| format!("{} mailboxes on {} rails in {} pages, version {}", w[2], w[1], w[3], w[0]);
        let (here, there) = (say(&ours), say(&theirs));
        // The fingerprint has no words of its own: what it is of does.
        let which = if here == there {
            format!("both have {here}, and the sizes of the mailboxes or their rails are not the same")
        } else {
            format!("{here} here, {there} there")
        };
        return Err(unavailable(format!("the exchange windows differ: {which}")));
    }
    Ok(theirs[PREFIX..].chunks_exact(RailEnd::WORDS).take(rails.len()).map(|w| RailEnd::decode(w.try_into().expect("10 words"))).collect())
}

/// One write each way on every rail: the link works, and the first exchange of a step does not pay
/// for the adapter's first look at the window. It ends when the write of the peer is here and the peer's
/// adapter has acknowledged the one of this rank: a link that carries one direction only is no link.
fn greet(shared: &Shared) -> Result<(), TpError> {
    let token = |rank: usize, rail: usize| (rank as u64 + 1) << 32 | (rail as u64 + 1);
    let layout = shared.window.layout();
    for (index, lane) in shared.lanes.iter().enumerate() {
        let mut lane = lock(lane);
        lane.rail.post_word(layout.greeting(index), token(shared.rank, index), GREETING).map_err(|e| shared.fail(format!("{}: {e}", lane.rail.name())))?;
    }
    let (start, mut spins) = (Instant::now(), 0);
    for (index, lane) in shared.lanes.iter().enumerate() {
        let word = shared.window.word(layout.greeting(index));
        let mut lane = lock(lane);
        loop {
            let arrived = word.load(Ordering::Acquire) == token(shared.peer(), index);
            if arrived && lane.greeted {
                break;
            }
            shared.reap(&mut lane)?;
            if let Some(e) = shared.lost() {
                return Err(e);
            }
            if start.elapsed() >= shared.options.connect_timeout {
                let what = if arrived { "the peer's adapter has not acknowledged a write" } else { "no write of the peer arrived" };
                return Err(shared.fail(format!("{}: {what} within {:?}", lane.rail.name(), shared.options.connect_timeout)));
            }
            pause(&mut spins);
        }
    }
    Ok(())
}

impl Transport for RdmaTransport {
    fn rank(&self) -> usize {
        self.shared.rank
    }

    fn world(&self) -> usize {
        2
    }

    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        let shared = &*self.shared;
        if shared.aborted() {
            return Err(TpError::Aborted);
        }
        let mailbox = shared.mailbox(shared.rank, dst, channel)?;
        if payload.len() > mailbox.capacity {
            return Err(TpError::Protocol(format!("{} values into a mailbox of {}", payload.len(), mailbox.capacity)));
        }
        let mut last = lock(&shared.outgoing[channel].last);
        if seq <= *last {
            return Err(TpError::Protocol(format!("sequence {seq} does not advance channel {channel} to rank {dst}")));
        }
        if let Some(why) = shared.failure.get() {
            return Err(unavailable(why.clone()));
        }
        shared.wait_sent(channel, *last, shared.options.send_timeout)?;
        shared.window.fill(channel, seq, payload);
        *last = seq;
        if shared.options.posting == Posting::Direct {
            let mut lane = lock(&shared.lanes[mailbox.rail]);
            shared.serve(&mut lane, channel)?;
        }
        shared.puts.fetch_add(1, Ordering::Relaxed);
        shared.bytes.fetch_add(4 * payload.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let shared = &*self.shared;
        shared.mailbox(src, shared.rank, channel)?;
        a_message(src, channel, seq)?;
        let (start, mut spins) = (Instant::now(), 0u32);
        loop {
            if shared.aborted() {
                return Err(TpError::Aborted);
            }
            // Before the flag: what is lost now cannot raise it after this look.
            let lost = shared.lost();
            let seen = shared.window.flag(channel);
            if seen > seq {
                return Err(TpError::Protocol(format!("channel {channel} from rank {src} is at {seen}, past {seq}")));
            }
            if seen == seq {
                break;
            }
            if let Some(e) = lost {
                return Err(e);
            }
            let waited = start.elapsed();
            if waited >= timeout {
                return Err(TpError::Timeout { src, channel, seq, waited });
            }
            if spins % 64 == 0 {
                shared.reap_all();
            }
            pause(&mut spins);
        }
        match shared.window.take(channel, seq, out) {
            Taken::Whole => Ok(()),
            Taken::Other(held) if held.seq < seq => Err(TpError::Protocol(format!(
                "channel {channel} from rank {src}: the flag of message {seq} came before the message; the area holds {}",
                held.seq
            ))),
            Taken::Other(held) => Err(TpError::Protocol(format!("channel {channel} from rank {src} moved from {seq} to {} while it was read", held.seq))),
            Taken::Length(values) => Err(TpError::Protocol(format!("channel {channel} holds {values} values, {} expected", out.len()))),
        }
    }

    /// `None` also while a newer message is on its way into the mailbox: it lands where the one
    /// before lay.
    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        let shared = &*self.shared;
        let mailbox = shared.mailbox(src, shared.rank, channel).ok()?;
        let seq = shared.window.flag(channel);
        let held = shared.window.held(channel);
        if seq == 0 || held.seq != seq || held.values > mailbox.capacity as u64 {
            return None;
        }
        out.clear();
        out.resize(held.values as usize, 0.0);
        (shared.window.take(channel, seq, out) == Taken::Whole).then_some(seq)
    }

    fn abort(&self) {
        let shared = &*self.shared;
        let layout = shared.window.layout();
        shared.window.word(layout.abort()).store(1, Ordering::Release);
        if !shared.abort_sent.swap(true, Ordering::AcqRel) && shared.failure.get().is_none() {
            // Best effort: the control connection says it too.
            let _ = lock(&shared.lanes[0]).rail.post_word(layout.abort(), 1, ABORT);
        }
        shared.control.abort();
    }

    fn is_aborted(&self) -> bool {
        self.shared.aborted()
    }
}

#[cfg(test)]
mod tests {
    use super::super::mock::{self, Delivery, Net};
    use super::*;

    /// A peer that passes the handshake and then names an end that no adapter has. It is refused by name
    /// before a queue pair or an address is made of it, and nothing is left behind.
    #[test]
    fn a_peer_with_an_impossible_end_is_refused() {
        // Words of `RailEnd::encode`: queue pair, packet number, MTU, and a window at the very end of the
        // address space, where the address of its first greeting would wrap.
        let ends: [&[(usize, u32)]; 5] = [&[(0, 1 << 24)], &[(1, u32::MAX)], &[(5, 0)], &[(5, 6)], &[(3, 0xffff_ff80), (4, u32::MAX)]];
        for changes in ends {
            let net = Net::new(Delivery::Immediate);
            let rail = RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(net.adapter("honest")) };
            let options = RdmaOptions::new(rail, &[1]);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let result = std::thread::scope(|scope| {
                scope.spawn(|| {
                    let control = TcpTransport::follower(addr, &TcpOptions::new(2, CONTROL_WORDS)).unwrap();
                    let mut words = [0f32; CONTROL_WORDS];
                    control.get(0, 0, 1, &mut words, options.connect_timeout).unwrap();
                    // The leader's own words, but for the end.
                    changes.iter().for_each(|&(at, value)| words[PREFIX + at] = f32::from_bits(value));
                    control.put(0, 0, 1, &words).unwrap();
                    let _ = control.put(0, 1, 1, &[0.0]);
                    // Until the leader has given up.
                    let _ = control.get(0, 1, 2, &mut [0.0], options.connect_timeout);
                });
                RdmaTransport::leader(&mock::verbs(), &listener, &options)
            });
            let why = result.unwrap_err().to_string();
            assert!(why.contains("the peer names an end that cannot be") && why.contains("honest port 1"), "{changes:x?}: {why}");
            net.check().unwrap();
        }
    }

    /// Two ranks on a net, each with a proxy and one mailbox of one value.
    fn proxied(net: &Net) -> (RdmaTransport, RdmaTransport) {
        let options = ["zero", "one"].map(|label| {
            let rail = RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(net.adapter(label)) };
            RdmaOptions { posting: Posting::Proxy { cpu: None }, ..RdmaOptions::new(rail, &[1]) }
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let verbs = mock::verbs();
        std::thread::scope(|scope| {
            let b = scope.spawn(|| RdmaTransport::follower(&verbs, addr, &options[1]).unwrap());
            (RdmaTransport::leader(&verbs, &listener, &options[0]).unwrap(), b.join().unwrap())
        })
    }

    /// Whether the proxy of a rank still has its thread, and with it its core.
    fn running(t: &RdmaTransport) -> bool {
        !t.proxy.as_ref().unwrap().thread.as_ref().unwrap().is_finished()
    }

    /// The proxy costs a core only while there is something to post. TP = 1 gets it back after an
    /// abort or a failure, before the transport is dropped.
    #[test]
    fn the_proxy_ends_with_the_session_not_with_the_transport() {
        for ending in [RdmaTransport::abort as fn(&RdmaTransport), RdmaTransport::sever] {
            let net = Net::new(Delivery::Immediate);
            let (a, b) = proxied(&net);
            assert!(running(&a) && running(&b));
            ending(&a);
            let start = Instant::now();
            while running(&a) {
                assert!(start.elapsed() < Duration::from_secs(20));
                std::thread::yield_now();
            }
            drop((a, b));
            net.check().unwrap();
        }
    }

    /// The peer is gone, by a death or by a plain drop, and this rank neither aborts nor posts: there
    /// is nobody left to post to, so its proxy ends too, and a `put` says who is missing.
    #[test]
    fn the_proxy_ends_when_the_peer_is_gone() {
        let mut spinning = Vec::new();
        for (ending, said) in [("death", "rank 1 is gone"), ("drop", "rank 1 has closed its end")] {
            let net = Net::new(Delivery::Immediate);
            let (a, b) = proxied(&net);
            let b = match ending {
                "death" => {
                    b.sever();
                    Some(b)
                }
                _ => {
                    drop(b);
                    None
                }
            };
            let start = Instant::now();
            while running(&a) && start.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            let put = a.put(1, 0, 1, &[1.0]);
            if running(&a) {
                spinning.push(format!("{ending}: after {:?}, and a put for nobody to post gave {put:?}", start.elapsed()));
            } else {
                assert!(matches!(&put, Err(TpError::Unavailable(why)) if why.contains(said)), "{ending}: a message for nobody to post: {put:?}");
            }
            drop((a, b));
            net.check().unwrap();
        }
        assert!(spinning.is_empty(), "the peer is gone, and the proxy of the rank that is left still spins: {spinning:#?}");
    }

    /// A peer that closes in order has said goodbye, and receives until this rank has said it too:
    /// the proxy goes on, and what is put then still arrives.
    #[test]
    fn the_proxy_stays_for_a_peer_that_waits_in_close() {
        let net = Net::new(Delivery::Immediate);
        let (a, b) = proxied(&net);
        let wait = Duration::from_secs(20);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| b.close(wait));
            let start = Instant::now();
            while a.shared.control.ended(1).is_none() {
                assert!(start.elapsed() < wait, "the goodbye of the peer did not arrive");
                std::thread::yield_now();
            }
            // Many rounds of the proxy.
            std::thread::sleep(Duration::from_millis(50));
            assert!(running(&a), "the peer waits for this rank, with its window");
            a.put(1, 0, 1, &[3.0]).unwrap();
            a.close(wait).unwrap();
            other.join().unwrap().unwrap();
        });
        assert_eq!(net.traffic().writes, 6, "two writes to itself, two greetings, the message and its flag");
        net.check().unwrap();
    }
}

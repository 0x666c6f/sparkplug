//! A [`Transport`] over TCP: ranks in separate processes, on one machine over loopback or on
//! two machines over a LAN, with the semantics of the mock fabric (ADR-009 "Decision details:
//! exchange"). The CPU stand-in for the RDMA WRITE data plane, and the baseline it must beat.
//!
//! - **Connection.** One TCP connection per pair of ranks, `TCP_NODELAY`, carries every mailbox
//!   of both directions; TCP's in-order delivery plays the part of the one reliable queue pair on
//!   which the payload write precedes the flag write. Rank `r` dials the ranks below it and
//!   accepts the ranks above it. A hello in each direction ([`wire`]) compares the format
//!   version, the world, the mailbox geometry, the payload byte order and a 32-byte digest chosen
//!   by the caller (ADR-009's handshake: payload hash, engine version, kernel build, plan
//!   digest). Any difference refuses the connection on both sides: a fallback, not a warning.
//!   Accepted connections introduce themselves side by side and without blocking the listener:
//!   one that says nothing, or half a hello, is dropped after [`TcpOptions::hello_timeout`] and
//!   costs the ranks nothing meanwhile, and one that its rank has left by the time it is read is
//!   passed over. A rank whose connection ends before the answer dials again. The wait for a rank lasts
//!   until [`TcpOptions::connect_timeout`]: a connection that ended says nothing of the rank behind it.
//!   A caller that knows more, because it started the rank and saw it end, says so and ends the wait
//!   ([`TcpTransport::establish_unless`]).
//! - **put** writes one frame — a 32-byte header, then the payload — with one `sendmsg` of two
//!   buffers: the header on the stack and the caller's values as they lie in memory. Nothing is
//!   staged or converted on the way out.
//! - **Receive.** One thread per connection, the analogue of the adapter's DMA engine, reads a
//!   header and then `recv`s the payload straight into the mailbox it names (module `mailbox`): no
//!   buffer in between. It raises the mailbox's flag last. It either sleeps in `recv` or polls
//!   it without blocking ([`RecvMode`]); polling is the pinned proxy thread of ADR-009 and costs
//!   a core.
//! - **get** spins on the flag exactly like [`crate::transport::MockEndpoint::get`] and copies
//!   the slot out. After [`TcpOptions::spin`] it sleeps on a condition variable that the receive
//!   threads ring, so a long wait costs no core.
//! - **Faults.** [`Transport::abort`] raises the local flag and sends an abort frame to every
//!   peer without waiting: a put stuck on a peer that stopped reading sends it when its own
//!   frame is out, and a socket that has no room for it is cut after a moment, which tells the
//!   peer as well. A connection that closes or breaks ends every wait on that peer at once with
//!   [`TpError::Unavailable`] — unlike an RDMA write, TCP tells the receiver — while what
//!   arrived before stays readable with `get` and `peek`. A put to a broken connection fails
//!   with [`TpError::Unavailable`] too. [`TcpTransport::sever`] cuts every connection, the
//!   cable pull of the fallback tests.
//!
//! A rank holds `(world − 1) · channels · 2 · capacity` FP32 values of receive slots, allocated
//! zeroed, so that memory is touched only where messages land.
pub(crate) mod mailbox;
pub mod wire;

use crate::transport::{a_message, Transport};
use crate::TpError;
use mailbox::{as_bytes, Mailbox};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use wire::{Header, Hello, Kind, HEADER_BYTES, HELLO_BYTES, MAGIC};

/// How a receive thread waits for the next frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecvMode {
    /// Sleeps in `recv` until bytes arrive: no core spent, a wake-up per message.
    #[default]
    Block,
    /// Polls `recv` without blocking: no wake-up, one core spent per connection.
    Spin,
}

/// How a transport is built. Both ends must agree on everything but the timing fields; the
/// hello checks the geometry and the digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcpOptions {
    /// Mailboxes per peer and direction.
    pub channels: usize,
    /// FP32 values a mailbox holds.
    pub capacity: usize,
    pub recv: RecvMode,
    /// How long a `get` spins on its flag before it sleeps until a receive thread rings.
    /// [`Duration::MAX`] spins for the whole wait.
    pub spin: Duration,
    /// Bound of dialing, accepting and the hello together.
    pub connect_timeout: Duration,
    /// How long an accepted connection may take to say who it is before it is dropped. It bounds
    /// what a stray client holds, not how long a rank may take to appear: a rank has the whole of
    /// `connect_timeout` to connect, sends its hello at once, and dials again if it is dropped
    /// all the same.
    pub hello_timeout: Duration,
    /// How long one write may block (`SO_SNDTIMEO`), not zero: a put into a peer that has stopped
    /// reading fails after this, or after twice this when the first part of the frame still fitted
    /// into the socket. A peer that reads slowly is not cut off as long as every write moves bytes.
    pub send_timeout: Duration,
    /// Compared in the hello: the caller's hash of what both ranks must share.
    pub digest: [u8; 32],
    /// A CPU to pin every receive thread of this rank to.
    pub recv_cpu: Option<usize>,
}

impl TcpOptions {
    /// `channels` mailboxes of `capacity` values per peer and direction; blocking receive, 200 µs
    /// of spinning per wait, 10 s to connect, 2 s for an accepted connection's hello, 10 s per
    /// send, a zero digest.
    pub fn new(channels: usize, capacity: usize) -> TcpOptions {
        TcpOptions {
            channels,
            capacity,
            recv: RecvMode::Block,
            spin: Duration::from_micros(200),
            connect_timeout: Duration::from_secs(10),
            hello_timeout: Duration::from_secs(2),
            send_timeout: Duration::from_secs(10),
            digest: [0; 32],
            recv_cpu: None,
        }
    }

    fn hello(&self, rank: usize, world: usize, welcome: bool) -> Hello {
        Hello {
            welcome,
            rank: rank as u32,
            world: world as u32,
            channels: self.channels as u32,
            capacity: self.capacity as u32,
            order: wire::native_order(),
            digest: self.digest,
        }
    }
}

/// Pins the calling thread to one CPU (`sched_setaffinity`).
pub fn pin_current_thread(cpu: usize) -> io::Result<()> {
    if cpu >= libc::CPU_SETSIZE as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("CPU {cpu} is outside the CPU set")));
    }
    // SAFETY: `cpu_set_t` is plain data and all-zero is the empty set; `CPU_SET` writes inside it
    // (the index is checked above); `sched_setaffinity` reads `size_of::<cpu_set_t>()` bytes of it.
    let status = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The end of a wait. A wait without one, such as [`Duration::MAX`], reaches beyond what an
/// [`Instant`] can name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Deadline(Option<Instant>);

impl Deadline {
    pub(crate) fn after(timeout: Duration) -> Deadline {
        Deadline(Instant::now().checked_add(timeout))
    }

    /// What is left of the wait, `None` once it is over.
    pub(crate) fn left(self) -> Option<Duration> {
        let Some(end) = self.0 else { return Some(Duration::MAX) };
        end.checked_duration_since(Instant::now()).filter(|left| !left.is_zero())
    }
}

/// Why a connection ended, as its receive thread saw it.
#[derive(Debug, Clone)]
enum End {
    /// The peer said it sends nothing more.
    Bye,
    /// The connection closed or broke.
    Lost(String),
    /// The peer sent something the format does not allow; the connection was cut.
    Protocol(String),
}

/// What the receive thread of one peer fills.
struct Inbox {
    mailboxes: Box<[Mailbox]>,
    ended: AtomicBool,
    end: Mutex<Option<End>>,
}

impl Inbox {
    fn finish(&self, end: End) {
        *lock(&self.end) = Some(end);
        self.ended.store(true, SeqCst);
    }

    fn error(&self, src: usize) -> TpError {
        let end = lock(&self.end).clone();
        match end {
            Some(End::Bye) => TpError::Unavailable(format!("rank {src} has closed its end of the connection")),
            Some(End::Lost(why)) => TpError::Unavailable(format!("rank {src} is gone: {why}")),
            Some(End::Protocol(why)) => TpError::Protocol(format!("rank {src} broke the wire format: {why}")),
            None => TpError::Unavailable(format!("rank {src}: the connection ended")),
        }
    }
}

/// The condition variable the receive threads ring for sleeping waits. Ringing costs one atomic
/// load when nobody sleeps.
struct Bell {
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cond: Condvar,
}

impl Bell {
    fn ring(&self) {
        if self.sleepers.load(SeqCst) > 0 {
            drop(lock(&self.lock));
            self.cond.notify_all();
        }
    }

    /// Sleeps for at most `timeout` unless `ready` holds. A ring between the check of `ready` and
    /// the sleep is not lost: the ringer takes the lock the check holds.
    fn sleep_unless(&self, ready: impl Fn() -> bool, timeout: Duration) {
        self.sleepers.fetch_add(1, SeqCst);
        let guard = lock(&self.lock);
        if !ready() {
            drop(self.cond.wait_timeout(guard, timeout).unwrap_or_else(PoisonError::into_inner));
        }
        self.sleepers.fetch_sub(1, SeqCst);
    }
}

/// What the transport and its receive threads share.
struct Shared {
    channels: usize,
    capacity: usize,
    abort: AtomicBool,
    closing: AtomicBool,
    severed: AtomicBool,
    /// Indexed by source rank; `None` for this rank.
    inboxes: Vec<Option<Inbox>>,
    bell: Bell,
    delivered: AtomicU64,
    bytes_in: AtomicU64,
}

/// The sending side of one connection.
struct Connection {
    peer: SocketAddr,
    /// Shared with the receive thread, not duplicated: one descriptor per peer is all a rank
    /// needs, and a leader that got its last one from `accept` can go on.
    stream: Arc<TcpStream>,
    send: Mutex<SendState>,
    /// An abort frame waiting for the send lock ([`Connection::post_abort`]).
    abort_pending: AtomicBool,
}

struct SendState {
    /// The last sequence number put into each mailbox of the peer.
    last: Vec<u64>,
    /// Set once a frame could not be written whole: the stream has lost its framing.
    broken: Option<String>,
    said_bye: bool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic of another thread must not turn into a second failure here.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How long an abort frame waits for room in the socket of a peer that has stopped reading. Then the
/// connection is cut: the peer finds its end behind what was sent before, and its waits end as well.
const ABORT_PATIENCE: Duration = Duration::from_millis(250);

impl Connection {
    fn new(peer: SocketAddr, stream: Arc<TcpStream>, channels: usize) -> Connection {
        let state = SendState { last: vec![0; channels], broken: None, said_bye: false };
        Connection { peer, stream, send: Mutex::new(state), abort_pending: AtomicBool::new(false) }
    }

    /// Runs `f` under the send lock, then sends an abort frame posted meanwhile. Every user of
    /// the lock but [`Connection::flush_abort`] goes through here.
    fn with_send<R>(&self, f: impl FnOnce(&mut SendState) -> R) -> R {
        let result = f(&mut lock(&self.send));
        self.flush_abort();
        result
    }

    /// Asks for an abort frame without waiting for the send lock: it goes out now if the lock is
    /// free, else right after the frame of the put that holds it. A put to a peer that has
    /// stopped reading holds the lock for up to the send timeout; an abort must not wait for it.
    fn post_abort(&self) {
        self.abort_pending.store(true, SeqCst);
        self.flush_abort();
    }

    /// Sends a posted abort frame if the send lock is free. The fences pair the flag with the
    /// lock: either the poster finds the lock free, or whoever releases it next finds the flag
    /// up ([`Connection::with_send`]), so a posted abort is never lost.
    fn flush_abort(&self) {
        loop {
            fence(SeqCst);
            if !self.abort_pending.load(SeqCst) {
                return;
            }
            let mut state = match self.send.try_lock() {
                Ok(state) => state,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                // The holder sends it when it lets go.
                Err(TryLockError::WouldBlock) => return,
            };
            if self.abort_pending.swap(false, SeqCst) {
                // Nobody puts after an abort: what follows on this connection is a goodbye.
                self.let_writes_block_for(ABORT_PATIENCE);
                let _ = self.send(&mut state, &Header::control(Kind::Abort), &[]);
            }
        }
    }

    /// Lowers the bound of every write from here on to `most`, if it is higher.
    fn let_writes_block_for(&self, most: Duration) {
        let now = self.stream.write_timeout().ok().flatten();
        if now.is_none_or(|now| now > most) {
            // Zero is no timeout to a socket. On an error the old bound holds.
            let _ = self.stream.set_write_timeout(Some(most.max(Duration::from_millis(1))));
        }
    }

    /// Tells the peer, once, that this rank sends nothing more. Best effort.
    fn bye(&self) {
        self.with_send(|state| {
            if !std::mem::replace(&mut state.said_bye, true) {
                let _ = self.send(state, &Header::control(Kind::Bye), &[]);
            }
        });
    }

    /// Writes one frame. A frame that cannot be written whole breaks the connection for good.
    fn send(&self, state: &mut SendState, header: &Header, payload: &[u8]) -> Result<(), String> {
        if let Some(why) = &state.broken {
            return Err(why.clone());
        }
        send_frame(&self.stream, &header.encode(), payload).map_err(|e| {
            let why = if e.kind() == io::ErrorKind::WouldBlock { "the peer stopped reading: the send timed out".to_string() } else { e.to_string() };
            let _ = self.stream.shutdown(Shutdown::Both);
            state.broken = Some(why.clone());
            why
        })
    }
}

/// `sendmsg` of a header and a payload until both are written; `MSG_NOSIGNAL` turns a closed
/// peer into `EPIPE` instead of a signal.
fn send_frame(stream: &TcpStream, header: &[u8], payload: &[u8]) -> io::Result<()> {
    let fd = stream.as_raw_fd();
    let (mut head, mut body) = (header, payload);
    while !head.is_empty() || !body.is_empty() {
        let mut iov = [
            libc::iovec { iov_base: head.as_ptr() as *mut libc::c_void, iov_len: head.len() },
            libc::iovec { iov_base: body.as_ptr() as *mut libc::c_void, iov_len: body.len() },
        ];
        let parts = if head.is_empty() {
            &mut iov[1..]
        } else if body.is_empty() {
            &mut iov[..1]
        } else {
            &mut iov[..]
        };
        // SAFETY: an all-zero `msghdr` is valid: no address, no control data, no flags.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = parts.as_mut_ptr();
        msg.msg_iovlen = parts.len() as _;
        // SAFETY: the iovecs point into `head` and `body`, which outlive the call; `sendmsg` only
        // reads through them, despite the `*mut` of the C declaration.
        let sent = unsafe { libc::sendmsg(fd, &msg, libc::MSG_NOSIGNAL) };
        if sent < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if sent == 0 {
            // Not what a stream socket does with bytes to send, and not something to repeat for ever.
            return Err(io::ErrorKind::WriteZero.into());
        }
        let mut sent = sent as usize;
        let from_head = sent.min(head.len());
        head = &head[from_head..];
        sent -= from_head;
        body = &body[sent..];
    }
    Ok(())
}

/// `recv` until `buf` is full. Blocking mode waits in the kernel for all of it (`MSG_WAITALL`);
/// spinning mode polls (`MSG_DONTWAIT`) and gives up when the transport is closing.
fn recv_exact(stream: &TcpStream, buf: &mut [u8], mode: RecvMode, closing: &AtomicBool) -> io::Result<()> {
    let fd = stream.as_raw_fd();
    let flags = match mode {
        RecvMode::Block => libc::MSG_WAITALL,
        RecvMode::Spin => libc::MSG_DONTWAIT,
    };
    let mut done = 0;
    while done < buf.len() {
        let rest = &mut buf[done..];
        // SAFETY: `rest` is writable for `rest.len()` bytes for the whole call.
        let got = unsafe { libc::recv(fd, rest.as_mut_ptr().cast(), rest.len(), flags) };
        if got > 0 {
            done += got as usize;
            continue;
        }
        if got == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the connection closed"));
        }
        let e = io::Error::last_os_error();
        match e.kind() {
            io::ErrorKind::Interrupted => {}
            io::ErrorKind::WouldBlock => {
                if closing.load(Relaxed) {
                    return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "the transport is closing"));
                }
                std::hint::spin_loop();
            }
            _ => return Err(e),
        }
    }
    Ok(())
}

/// The receive thread of the connection to `src`.
fn receive(shared: Arc<Shared>, src: usize, stream: &TcpStream, mode: RecvMode, cpu: Option<usize>) {
    if let Some(cpu) = cpu {
        // Pinning is a request: on failure the thread runs where the scheduler puts it.
        let _ = pin_current_thread(cpu);
    }
    let inbox = shared.inboxes[src].as_ref().expect("an inbox for every peer");
    let lost = |e: io::Error| {
        if shared.severed.load(SeqCst) {
            End::Lost("this rank severed its connections".into())
        } else if shared.closing.load(SeqCst) {
            End::Lost("this rank closed the transport".into())
        } else {
            End::Lost(e.to_string())
        }
    };
    let end = loop {
        let mut bytes = [0u8; HEADER_BYTES];
        if let Err(e) = recv_exact(stream, &mut bytes, mode, &shared.closing) {
            break lost(e);
        }
        let header = match Header::decode(&bytes) {
            Ok(header) => header,
            Err(why) => break End::Protocol(why),
        };
        match header.kind {
            Kind::Data => {
                let (channel, len) = (header.channel as usize, header.len as usize);
                if channel >= shared.channels || len > shared.capacity {
                    break End::Protocol(format!("{len} values for mailbox {channel}, of {} mailboxes of {} values", shared.channels, shared.capacity));
                }
                let mailbox = &inbox.mailboxes[channel];
                if header.seq <= mailbox.flag() {
                    break End::Protocol(format!("sequence {} does not advance mailbox {channel} from {}", header.seq, mailbox.flag()));
                }
                if let Err(e) = mailbox.write(header.seq, len, |slot| recv_exact(stream, slot, mode, &shared.closing)) {
                    break lost(e);
                }
                shared.delivered.fetch_add(1, Relaxed);
                shared.bytes_in.fetch_add(4 * len as u64, Relaxed);
                shared.bell.ring();
            }
            Kind::Abort => {
                shared.abort.store(true, SeqCst);
                shared.bell.ring();
            }
            Kind::Bye => break End::Bye,
        }
    };
    if matches!(end, End::Protocol(_)) {
        let _ = stream.shutdown(Shutdown::Both);
    }
    inbox.finish(end);
    shared.bell.ring();
}

/// One rank's end of a TCP mesh.
pub struct TcpTransport {
    rank: usize,
    world: usize,
    options: TcpOptions,
    shared: Arc<Shared>,
    /// Indexed by peer rank; `None` for this rank.
    connections: Vec<Option<Connection>>,
    threads: Vec<JoinHandle<()>>,
    puts: AtomicU64,
    bytes_out: AtomicU64,
}

impl std::fmt::Debug for TcpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let peers: Vec<_> = self.connections.iter().enumerate().filter_map(|(r, c)| c.as_ref().map(|c| (r, c.peer))).collect();
        f.debug_struct("TcpTransport").field("rank", &self.rank).field("world", &self.world).field("peers", &peers).field("options", &self.options).finish()
    }
}

fn unavailable(what: impl std::fmt::Display) -> TpError {
    TpError::Unavailable(what.to_string())
}

/// Dials `addr`, says who this rank is and returns the connection with the answer. Tries until
/// `deadline`: the rank there may not be listening yet, and a connection that ends before the
/// answer is no refusal, which comes with a hello. The rank was restarted, another process had
/// its port for a moment, or `ours` reached it late ([`TcpOptions::hello_timeout`]).
fn dial(addr: SocketAddr, ours: &Hello, deadline: Deadline) -> Result<(TcpStream, Hello), String> {
    let mut last = String::from("no time to dial");
    while let Some(left) = deadline.left() {
        match TcpStream::connect_timeout(&addr, left.min(Duration::from_secs(1))) {
            Ok(stream) => match exchange_hellos(&stream, ours, deadline) {
                Ok(answer) => return answer.map(|theirs| (stream, theirs)),
                Err(why) => last = why,
            },
            Err(e) => last = format!("did not accept a connection in time: {e}"),
        }
        std::thread::sleep(Duration::from_millis(10).min(deadline.left().unwrap_or_default()));
    }
    Err(last)
}

/// Sends `ours` and reads the answer, or why this side cannot read it. An error is no answer: the
/// rank may give one to the next connection.
fn exchange_hellos(mut stream: &TcpStream, ours: &Hello, deadline: Deadline) -> Result<Result<Hello, String>, String> {
    let ended = |e: io::Error| format!("ended the connection before its hello: {e}");
    let ours = ours.encode();
    stream.write_all(&ours).map_err(ended)?;
    let (mut answer, mut have) = ([0u8; HELLO_BYTES], 0);
    while have < HELLO_BYTES {
        // For every read what is left of the whole time: a peer that sends a byte now and then does
        // not get more of it.
        let left = deadline.left().ok_or("sent no hello in time")?;
        match stream.set_read_timeout(Some(left)).and_then(|()| stream.read(&mut answer[have..])) {
            Ok(0) => return Err(ended(io::ErrorKind::UnexpectedEof.into())),
            Ok(n) => have += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Err("sent no hello in time".into()),
            Err(e) => return Err(ended(e)),
        }
        if let Err(why) = wire::check_start(&answer[..have]) {
            return Ok(Err(why));
        }
    }
    stream.set_read_timeout(None).map_err(ended)?;
    if answer == ours {
        // A welcome is never what this side said. On one machine TCP connects a socket to itself
        // when nobody listens on the port and the system picks the same one for the dialer.
        return Err("sent this rank's own hello back: nobody listens there yet".into());
    }
    Ok(Hello::decode(&answer))
}

/// Whether the peer still holds its end of a connection. Bytes that wait there are left.
fn is_open(stream: &TcpStream) -> bool {
    let mut byte = 0u8;
    // SAFETY: one writable byte, for the length of the call.
    let got = unsafe { libc::recv(stream.as_raw_fd(), (&raw mut byte).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
    got > 0 || got < 0 && matches!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted)
}

/// Whether `accept` on the listener returns at once.
fn is_nonblocking(listener: &TcpListener) -> io::Result<bool> {
    // SAFETY: `F_GETFL` takes no argument and changes nothing.
    match unsafe { libc::fcntl(listener.as_raw_fd(), libc::F_GETFL) } {
        -1 => Err(io::Error::last_os_error()),
        flags => Ok(flags & libc::O_NONBLOCK != 0),
    }
}

/// Accepted connections whose hello is not whole yet. A rank's hello follows its connection at
/// once, so a listener with more of them than this is being scanned, and the one that has been
/// quiet the longest makes room.
const MAX_GREETINGS: usize = 64;

/// What an accepted connection has said so far.
enum Heard {
    /// Bytes are missing.
    Part,
    Hello(Hello),
    /// A rank by its magic, but not with a hello this side can read: another version of the format.
    Foreign(String),
    /// Nothing of this format, or the connection has ended.
    Stray,
}

/// An accepted connection on the way to a whole hello.
struct Greeting {
    stream: TcpStream,
    addr: SocketAddr,
    since: Instant,
    bytes: [u8; HELLO_BYTES],
    have: usize,
}

impl Greeting {
    fn new(stream: TcpStream, addr: SocketAddr) -> io::Result<Greeting> {
        stream.set_nonblocking(true)?;
        Ok(Greeting { stream, addr, since: Instant::now(), bytes: [0; HELLO_BYTES], have: 0 })
    }

    /// Takes what has arrived, without waiting and without reading past the hello: frames may
    /// follow it.
    fn poll(&mut self) -> Heard {
        while self.have < HELLO_BYTES {
            match (&self.stream).read(&mut self.bytes[self.have..]) {
                Ok(0) => return Heard::Stray,
                Ok(n) => self.have += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Heard::Part,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Heard::Stray,
            }
            // Another version may have a shorter hello and wait for the answer already.
            if let Err(why) = wire::check_start(&self.bytes[..self.have]) {
                return self.unreadable(why);
            }
        }
        match Hello::decode(&self.bytes) {
            // Its rank may have gone, or given this connection up, before the listener was served: a
            // welcome would vanish, and the place be taken when the rank dials again.
            Ok(_) if !is_open(&self.stream) => Heard::Stray,
            Ok(hello) => Heard::Hello(hello),
            Err(why) => self.unreadable(why),
        }
    }

    fn unreadable(&self, why: String) -> Heard {
        if self.bytes.starts_with(&MAGIC) {
            Heard::Foreign(why)
        } else {
            Heard::Stray
        }
    }
}

/// Answers a hello. Blocking from here on, for `put` and the receive thread.
fn answer(mut stream: &TcpStream, welcome: &Hello) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.write_all(&welcome.encode())
}

/// Connections by peer rank while a mesh is being built.
type Streams = [Option<(TcpStream, SocketAddr)>];

/// Whether `peer` has its place and still is at the other end of its connection.
fn is_there(streams: &Streams, peer: usize) -> bool {
    streams[peer].as_ref().is_some_and(|(stream, _)| is_open(stream))
}

impl TcpTransport {
    /// Rank `rank` of `world`: dials ranks `0..rank` at `lower` (in rank order) and accepts ranks
    /// `rank + 1..world` on `listener`, which must be given unless this is the last rank. Waits
    /// at most [`TcpOptions::connect_timeout`] in all.
    pub fn establish(rank: usize, world: usize, listener: Option<&TcpListener>, lower: &[SocketAddr], options: &TcpOptions) -> Result<TcpTransport, TpError> {
        Self::establish_unless(rank, world, listener, lower, options, &mut || None)
    }

    /// As [`TcpTransport::establish`], for a caller that can tell when a rank above this one will not
    /// come. `gone` is asked while such a rank is waited for, about once a millisecond; its reason ends
    /// the wait and is the error. The handshake cannot know it: a connection that ends before its hello
    /// is a stray client, or a rank that dials again.
    pub fn establish_unless(
        rank: usize,
        world: usize,
        listener: Option<&TcpListener>,
        lower: &[SocketAddr],
        options: &TcpOptions,
        gone: &mut dyn FnMut() -> Option<String>,
    ) -> Result<TcpTransport, TpError> {
        if world == 0 || rank >= world || lower.len() != rank {
            return Err(TpError::Protocol(format!("rank {rank} of a world of {world} with {} lower addresses", lower.len())));
        }
        if options.channels == 0 || u32::try_from(options.channels).is_err() || u32::try_from(options.capacity).is_err() || u32::try_from(world).is_err() {
            return Err(TpError::Protocol(format!("{} mailboxes of {} values", options.channels, options.capacity)));
        }
        if options.send_timeout.is_zero() {
            // The socket would refuse it only when the peer is connected already.
            return Err(TpError::Protocol("a send timeout of zero: no write could block at all".into()));
        }
        if rank + 1 < world && listener.is_none() {
            return Err(TpError::Protocol(format!("rank {rank} of {world} accepts ranks above it and needs a listener")));
        }
        let deadline = Deadline::after(options.connect_timeout);
        let ours = options.hello(rank, world, false);
        let mut streams: Vec<Option<(TcpStream, SocketAddr)>> = (0..world).map(|_| None).collect();
        for (peer, &addr) in lower.iter().enumerate() {
            let (stream, theirs) = dial(addr, &ours, deadline).map_err(|why| unavailable(format!("rank {peer} at {addr}: {why}")))?;
            if !theirs.welcome || theirs.rank as usize != peer {
                return Err(unavailable(format!("{addr} answered as rank {} (welcome: {}), not as rank {peer}", theirs.rank, theirs.welcome)));
            }
            if let Some(why) = ours.mismatch(&theirs) {
                return Err(unavailable(format!("handshake with rank {peer} at {addr}: {why}")));
            }
            streams[peer] = Some((stream, addr));
        }
        if let Some(listener) = listener.filter(|_| rank + 1 < world) {
            Self::accept_above(rank, world, listener, options, deadline, &mut streams, gone)?;
        }
        Self::start(rank, world, options, streams)
    }

    /// Accepts ranks `rank + 1..world` into `streams`, and leaves the listener as it found it.
    fn accept_above(
        rank: usize,
        world: usize,
        listener: &TcpListener,
        options: &TcpOptions,
        deadline: Deadline,
        streams: &mut Streams,
        gone: &mut dyn FnMut() -> Option<String>,
    ) -> Result<(), TpError> {
        let before = is_nonblocking(listener).map_err(unavailable)?;
        listener.set_nonblocking(true).map_err(unavailable)?;
        let result = Self::rendezvous(rank, world, listener, options, deadline, streams, gone);
        let restored = listener.set_nonblocking(before);
        result.and(restored.map_err(unavailable))
    }

    fn rendezvous(
        rank: usize,
        world: usize,
        listener: &TcpListener,
        options: &TcpOptions,
        deadline: Deadline,
        streams: &mut Streams,
        gone: &mut dyn FnMut() -> Option<String>,
    ) -> Result<(), TpError> {
        let welcome = options.hello(rank, world, true);
        let mut greetings: Vec<Greeting> = Vec::new();
        let mut refused: Option<io::Error> = None;
        // A rank that went away while the others were waited for has to come again.
        while (rank + 1..world).any(|peer| !is_there(streams, peer)) {
            let missing = |streams: &Streams| (rank + 1..world).filter(|&r| !is_there(streams, r)).collect::<Vec<usize>>();
            if deadline.left().is_none() {
                let why = refused.map_or(String::new(), |e| format!(" (last error of accept: {e})"));
                return Err(unavailable(format!("ranks {:?} did not connect to rank {rank} in time{why}", missing(streams))));
            }
            let mut idle = true;
            match listener.accept() {
                Ok((stream, addr)) => {
                    idle = false;
                    if greetings.len() == MAX_GREETINGS {
                        greetings.remove(0);
                    }
                    greetings.extend(Greeting::new(stream, addr));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                // About the connection that was to be accepted (it is gone already) or about this
                // moment (no descriptor left), not about the next one: the deadline is the bound.
                Err(e) => refused = Some(e),
            }
            let mut at = 0;
            while at < greetings.len() {
                match greetings[at].poll() {
                    Heard::Part if greetings[at].since.elapsed() < options.hello_timeout => at += 1,
                    // A stray client: keep waiting for the real ones.
                    Heard::Part | Heard::Stray => drop(greetings.remove(at)),
                    Heard::Foreign(why) => {
                        let Greeting { stream, addr, .. } = greetings.remove(at);
                        // Best effort: the peer learns this side's version from the answer.
                        let _ = answer(&stream, &welcome);
                        return Err(unavailable(format!("handshake with {addr}: {why}")));
                    }
                    Heard::Hello(theirs) => {
                        idle = false;
                        let Greeting { stream, addr, .. } = greetings.remove(at);
                        if let Some(peer) = Self::admit(&welcome, &theirs, &stream, addr, streams)? {
                            streams[peer] = Some((stream, addr));
                        }
                    }
                }
            }
            if idle {
                // Nothing came in this round: the moment to ask whether anything can.
                if let Some(why) = gone() {
                    return Err(unavailable(format!("ranks {:?} did not connect to rank {rank}: {why}", missing(streams))));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        Ok(())
    }

    /// Answers the hello of an accepted connection and returns the rank it belongs to, or `None`
    /// if the connection broke before the answer was out. A rank that is there already may come
    /// again if its first connection has ended: it was restarted while the others are waited for.
    fn admit(welcome: &Hello, theirs: &Hello, stream: &TcpStream, addr: SocketAddr, streams: &Streams) -> Result<Option<usize>, TpError> {
        // Before anything is compared, so that a mismatched peer learns what this side expects.
        if answer(stream, welcome).is_err() {
            return Ok(None);
        }
        let (rank, peer) = (welcome.rank as usize, theirs.rank as usize);
        if let Some(why) = welcome.mismatch(theirs) {
            return Err(unavailable(format!("handshake with rank {peer} at {addr}: {why}")));
        }
        if theirs.welcome || peer <= rank || peer >= streams.len() || is_there(streams, peer) {
            let world = streams.len();
            return Err(unavailable(format!("{addr} introduced itself as rank {peer} (welcome: {}) to rank {rank} of {world}", theirs.welcome)));
        }
        Ok(Some(peer))
    }

    fn start(rank: usize, world: usize, options: &TcpOptions, streams: Vec<Option<(TcpStream, SocketAddr)>>) -> Result<TcpTransport, TpError> {
        let shared = Arc::new(Shared {
            channels: options.channels,
            capacity: options.capacity,
            abort: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            severed: AtomicBool::new(false),
            inboxes: (0..world)
                .map(|r| {
                    (r != rank).then(|| Inbox {
                        mailboxes: (0..options.channels).map(|_| Mailbox::new(options.capacity)).collect(),
                        ended: AtomicBool::new(false),
                        end: Mutex::new(None),
                    })
                })
                .collect(),
            bell: Bell { sleepers: AtomicUsize::new(0), lock: Mutex::new(()), cond: Condvar::new() },
            delivered: AtomicU64::new(0),
            bytes_in: AtomicU64::new(0),
        });
        let mut transport = TcpTransport {
            rank,
            world,
            options: options.clone(),
            shared: Arc::clone(&shared),
            connections: (0..world).map(|_| None).collect(),
            threads: Vec::new(),
            puts: AtomicU64::new(0),
            bytes_out: AtomicU64::new(0),
        };
        for (peer, entry) in streams.into_iter().enumerate() {
            let Some((stream, addr)) = entry else { continue };
            stream
                .set_nodelay(true)
                .and_then(|()| stream.set_write_timeout(Some(options.send_timeout)))
                .map_err(|e| unavailable(format!("rank {peer} at {addr}: {e}")))?;
            let stream = Arc::new(stream);
            let reader = Arc::clone(&stream);
            let (shared, mode, cpu) = (Arc::clone(&shared), options.recv, options.recv_cpu);
            let thread = std::thread::Builder::new()
                .name(format!("sparkplug-tp-rx{peer}"))
                .spawn(move || receive(shared, peer, &reader, mode, cpu))
                .map_err(|e| unavailable(format!("receive thread for rank {peer}: {e}")))?;
            transport.threads.push(thread);
            transport.connections[peer] = Some(Connection::new(addr, stream, options.channels));
        }
        Ok(transport)
    }

    /// Rank 0 of two: accepts rank 1 on `listener`.
    pub fn leader(listener: &TcpListener, options: &TcpOptions) -> Result<TcpTransport, TpError> {
        Self::establish(0, 2, Some(listener), &[], options)
    }

    /// Rank 0 of two, as [`TcpTransport::establish_unless`] has it: `gone` ends the wait for rank 1.
    pub fn leader_unless(listener: &TcpListener, options: &TcpOptions, gone: &mut dyn FnMut() -> Option<String>) -> Result<TcpTransport, TpError> {
        Self::establish_unless(0, 2, Some(listener), &[], options, gone)
    }

    /// Rank 1 of two: dials rank 0 at `leader`.
    pub fn follower(leader: SocketAddr, options: &TcpOptions) -> Result<TcpTransport, TpError> {
        Self::establish(1, 2, None, &[leader], options)
    }

    pub fn options(&self) -> &TcpOptions {
        &self.options
    }

    /// The address of `rank` as this rank sees it.
    pub fn peer_addr(&self, rank: usize) -> Option<SocketAddr> {
        self.connections.get(rank)?.as_ref().map(|c| c.peer)
    }

    /// Data frames this rank has written.
    pub fn puts(&self) -> u64 {
        self.puts.load(Relaxed)
    }

    /// Payload bytes this rank has written.
    pub fn bytes_sent(&self) -> u64 {
        self.bytes_out.load(Relaxed)
    }

    /// Data frames delivered into this rank's mailboxes.
    pub fn delivered(&self) -> u64 {
        self.shared.delivered.load(Relaxed)
    }

    /// Payload bytes delivered into this rank's mailboxes.
    pub fn bytes_received(&self) -> u64 {
        self.shared.bytes_in.load(Relaxed)
    }

    /// Cuts every connection now, as a pulled cable or a dead process would: waits on both sides
    /// end with [`TpError::Unavailable`], puts fail, and what arrived stays readable.
    pub fn sever(&self) {
        self.shared.severed.store(true, SeqCst);
        for connection in self.connections.iter().flatten() {
            // Shut down first: it ends a send that blocks while holding the lock below.
            let _ = connection.stream.shutdown(Shutdown::Both);
            connection.with_send(|state| {
                state.broken.get_or_insert_with(|| "this rank severed its connections".into());
            });
        }
    }

    /// Ends the session in order: tells every peer that this rank sends nothing more and waits,
    /// at most `timeout`, until every peer has said the same. Unlike a plain drop, no peer can
    /// then be cut off while its last message is in flight.
    pub fn close(self, timeout: Duration) -> Result<(), TpError> {
        let deadline = Deadline::after(timeout);
        for connection in self.connections.iter().flatten() {
            // A peer that has stopped reading holds the goodbye up no longer than the wait may last.
            connection.let_writes_block_for(deadline.left().unwrap_or_default());
            connection.bye();
        }
        let all_ended = || self.shared.inboxes.iter().flatten().all(|inbox| inbox.ended.load(SeqCst));
        while !all_ended() {
            let Some(left) = deadline.left() else { break };
            self.shared.bell.sleep_unless(all_ended, left.min(Duration::from_millis(5)));
        }
        let problems: Vec<String> = self
            .shared
            .inboxes
            .iter()
            .enumerate()
            .filter_map(|(src, inbox)| {
                let inbox = inbox.as_ref()?;
                // Bound first: a guard in the scrutinee would live through the arms, and
                // `Inbox::error` takes the same lock.
                let end = lock(&inbox.end).clone();
                match end {
                    Some(End::Bye) => None,
                    Some(_) => Some(inbox.error(src).to_string()),
                    None => Some(format!("rank {src} did not close its end within {timeout:?}")),
                }
            })
            .collect();
        drop(self);
        if problems.is_empty() {
            Ok(())
        } else {
            Err(TpError::Unavailable(problems.join("; ")))
        }
    }

    /// Why nothing more arrives from `src`: it said goodbye, or its connection is gone.
    #[cfg(feature = "rdma")]
    pub(crate) fn ended(&self, src: usize) -> Option<TpError> {
        let inbox = self.shared.inboxes.get(src)?.as_ref()?;
        inbox.ended.load(SeqCst).then(|| inbox.error(src))
    }

    /// Why nothing reaches `dst` any more. Not a goodbye: a rank that closes in order still
    /// receives until this one has said goodbye too.
    #[cfg(feature = "rdma")]
    pub(crate) fn gone(&self, dst: usize) -> Option<TpError> {
        let inbox = self.shared.inboxes.get(dst)?.as_ref()?;
        let goodbye = || matches!(*lock(&inbox.end), Some(End::Bye));
        (inbox.ended.load(SeqCst) && !goodbye()).then(|| inbox.error(dst))
    }

    /// Why `dst` receives nothing any more, as [`TcpTransport::gone`] has it, and also after a goodbye
    /// once `dst` has let go of the connection: a rank that closes in order holds it until this one has
    /// said goodbye too, and one that was dropped does not. The receive thread ends with the goodbye,
    /// so the look at the socket is taken here, and only then.
    #[cfg(feature = "rdma")]
    pub(crate) fn left(&self, dst: usize) -> Option<TpError> {
        let inbox = self.shared.inboxes.get(dst)?.as_ref()?;
        if !inbox.ended.load(SeqCst) {
            return None;
        }
        let goodbye = matches!(*lock(&inbox.end), Some(End::Bye));
        let holds_on = || self.connections.get(dst).and_then(Option::as_ref).is_some_and(|connection| is_open(&connection.stream));
        (!goodbye || !holds_on()).then(|| inbox.error(dst))
    }

    fn no_mailbox(&self, src: usize, dst: usize, channel: usize) -> TpError {
        TpError::Protocol(format!("no mailbox for rank {src} to rank {dst}, channel {channel}"))
    }

    fn inbox(&self, src: usize, channel: usize) -> Result<&Inbox, TpError> {
        match self.shared.inboxes.get(src) {
            Some(Some(inbox)) if channel < self.options.channels => Ok(inbox),
            _ => Err(self.no_mailbox(src, self.rank, channel)),
        }
    }
}

impl Transport for TcpTransport {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world(&self) -> usize {
        self.world
    }

    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        if self.shared.abort.load(SeqCst) {
            return Err(TpError::Aborted);
        }
        let connection = match self.connections.get(dst) {
            Some(Some(connection)) if channel < self.options.channels => connection,
            _ => return Err(self.no_mailbox(self.rank, dst, channel)),
        };
        if payload.len() > self.options.capacity {
            return Err(TpError::Protocol(format!("{} values into a mailbox of {}", payload.len(), self.options.capacity)));
        }
        connection.with_send(|state| {
            if seq == 0 || seq <= state.last[channel] {
                return Err(TpError::Protocol(format!("sequence {seq} does not advance channel {channel} to rank {dst}")));
            }
            let header = Header { kind: Kind::Data, channel: channel as u32, len: payload.len() as u32, seq };
            connection.send(state, &header, as_bytes(payload)).map_err(|why| TpError::Unavailable(format!("rank {dst} at {}: {why}", connection.peer)))?;
            state.last[channel] = seq;
            Ok(())
        })?;
        self.puts.fetch_add(1, Relaxed);
        self.bytes_out.fetch_add(4 * payload.len() as u64, Relaxed);
        Ok(())
    }

    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        let inbox = self.inbox(src, channel)?;
        a_message(src, channel, seq)?;
        let mailbox = &inbox.mailboxes[channel];
        let shared = &*self.shared;
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if shared.abort.load(SeqCst) {
                return Err(TpError::Aborted);
            }
            let seen = mailbox.flag();
            if seen > seq {
                return Err(TpError::Protocol(format!("channel {channel} from rank {src} is at {seen}, past {seq}")));
            }
            if seen == seq {
                break;
            }
            if inbox.ended.load(SeqCst) {
                // The receive thread raises a flag before it records the end: look once more.
                if mailbox.flag() == seq {
                    break;
                }
                return Err(inbox.error(src));
            }
            let waited = start.elapsed();
            if waited >= timeout {
                return Err(TpError::Timeout { src, channel, seq, waited });
            }
            if waited < self.options.spin {
                spins = spins.wrapping_add(1);
                if spins % 256 == 0 {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            } else {
                let ready = || shared.abort.load(SeqCst) || mailbox.flag() >= seq || inbox.ended.load(SeqCst);
                shared.bell.sleep_unless(ready, (timeout - waited).min(Duration::from_millis(5)));
            }
        }
        let copied = mailbox.read(|held, values| {
            if held != seq {
                return Err(TpError::Protocol(format!("channel {channel} from rank {src} moved from {seq} to {held} before it was read")));
            }
            if values.len() != out.len() {
                return Err(TpError::Protocol(format!("channel {channel} holds {} values, {} expected", values.len(), out.len())));
            }
            out.copy_from_slice(values);
            Ok(())
        });
        copied.unwrap_or_else(|| Err(TpError::Protocol(format!("channel {channel} from rank {src} lost its message"))))?;
        // The producer may not reuse a mailbox before its consumer is done with it (see
        // `allreduce`): a flag that moved during the copy means the rule was broken.
        let after = mailbox.flag();
        if after != seq {
            return Err(TpError::Protocol(format!("channel {channel} from rank {src} moved from {seq} to {after} while it was read")));
        }
        Ok(())
    }

    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        let inbox = self.inbox(src, channel).ok()?;
        inbox.mailboxes[channel].read(|seq, values| {
            out.clear();
            out.extend_from_slice(values);
            seq
        })
    }

    fn abort(&self) {
        let was_up = self.shared.abort.swap(true, SeqCst);
        self.shared.bell.ring();
        if !was_up {
            for connection in self.connections.iter().flatten() {
                connection.post_abort();
            }
        }
    }

    fn is_aborted(&self) -> bool {
        self.shared.abort.load(SeqCst)
    }
}

impl Drop for TcpTransport {
    fn drop(&mut self) {
        self.shared.closing.store(true, SeqCst);
        for connection in self.connections.iter().flatten() {
            connection.bye();
            let _ = connection.stream.shutdown(Shutdown::Both);
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests;

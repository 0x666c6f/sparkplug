//! A client's connection, shared between hyper and the handlers of its requests.
//!
//! hyper drops a handler when its client leaves, but it only looks for that while it holds no
//! unread byte of the client's: a line break after the body, or the next request of a pipeline,
//! and it stops looking until the answer is written. Of a client that stays and does not read it
//! says nothing at all. So hyper drives the socket through [`Io`], and a handler watches it, and
//! if need be closes it, through [`Conn`].
//!
//! Nor does hyper mind a client that stops in the middle of a request, which would keep its connection
//! for ever, and with it a server that wants to stop: [`Io`] does.
use std::future::Future;
use std::io::{self, IoSlice};
use std::net::{Shutdown, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{ready, Context, Poll, Waker};
use std::time::Duration;

use axum::extract::connect_info::{ConnectInfo, Connected};
use axum::extract::Request;
use axum::serve::{IncomingStream, Listener};
use socket2::{SockRef, TcpKeepalive};
use tokio::io::{AsyncRead, AsyncWrite, Interest, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Instant, Sleep};

use crate::{ConnCounters, ServerConfig};

/// How often a socket that holds unread bytes is looked at again: those bytes keep it readable, so
/// waiting for it to become readable would not wait.
const RECHECK: Duration = Duration::from_millis(200);

/// Bytes the kernel takes for a client beyond what it can send at once. The default lets several
/// megabytes pile up in the socket of a client that stopped reading, which at the pace of a chat
/// stream takes minutes to fill: until then the server would not notice.
#[cfg(target_os = "linux")]
const UNSENT_BYTES: u32 = 128 << 10;

/// How long a server that closes waits for the rest of a request. Shorter than what `serve` of the CLI
/// gives it for its end.
const LAST_CHANCE: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct Shared {
    tcp: TcpStream,
    /// Whether a request has begun to arrive, and not all of it is there.
    arriving: AtomicBool,
    /// Whether the client took too long with that.
    late: AtomicBool,
    aborted: AtomicBool,
    /// hyper, while it waits for room to write.
    writer: Mutex<Option<Waker>>,
    /// Whether the kernel gave the client up (see [`watch_for_silence`]).
    timed_out: Mutex<bool>,
}

impl Shared {
    fn new(tcp: TcpStream) -> Shared {
        Shared {
            tcp,
            arriving: AtomicBool::new(false),
            late: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            writer: Mutex::new(None),
            timed_out: Mutex::new(false),
        }
    }

    /// Makes a call on the socket. The kernel tells once why a connection failed, to whoever makes
    /// the next call, so all of them are made here, and one at a time.
    fn call<T>(&self, call: impl FnOnce(&TcpStream) -> io::Result<T>) -> io::Result<T> {
        let mut timed_out = self.timed_out.lock().unwrap();
        let result = call(&self.tcp);
        *timed_out |= result.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::TimedOut);
        result
    }
}

/// One accepted connection.
#[derive(Clone, Debug)]
pub(crate) struct Conn(Arc<Shared>);

impl Conn {
    /// The rest of the request is waited for. Of one whose beginning came along with the request before it,
    /// [`Io`] cannot tell.
    pub fn arriving(&self) {
        self.0.arriving.store(true, Ordering::SeqCst);
    }

    /// Nothing more of the request is expected: all of it has arrived, or it is answered without the rest.
    /// Until then the client may not be silent for longer than [`ServerConfig::client_timeout`].
    pub fn arrived(&self) {
        self.0.arriving.store(false, Ordering::SeqCst);
    }

    /// Whether the client was silent for too long, and the request is not going to be complete.
    pub fn late(&self) -> bool {
        self.0.late.load(Ordering::SeqCst)
    }

    /// Resolves once the client has closed the connection or lost it.
    pub async fn left(&self) {
        loop {
            match self.0.tcp.ready(Interest::READABLE).await {
                Ok(ready) if ready.is_read_closed() => return,
                Ok(_) => tokio::time::sleep(RECHECK).await,
                Err(_) => return,
            }
        }
    }

    /// Of a connection that is lost: whether that is because the client took nothing of what was there
    /// for it, or gave no sign of life, for as long as it may.
    pub fn timed_out(&self) -> bool {
        let _ = self.0.call(|tcp| tcp.take_error()?.map_or(Ok(()), Err));
        *self.0.timed_out.lock().unwrap()
    }

    /// Closes the connection at once and forgets what was still on its way to the client.
    pub fn abort(&self) {
        // With a linger of zero the last close resets the connection. Otherwise the kernel would
        // keep the unsent bytes, and go on offering them to a client that does not take any.
        let _ = SockRef::from(&self.0.tcp).set_linger(Some(Duration::ZERO));
        // hyper closes it when a write fails. Shutting the socket down would fail one as well, but
        // it sends an orderly end after the bytes that are left: a client that reads on just then
        // would see that instead of the reset.
        self.0.aborted.store(true, Ordering::SeqCst);
        if let Some(writer) = self.0.writer.lock().unwrap().take() {
            writer.wake();
        }
    }
}

/// The connection that a request came over. An application that is called without a server has none.
pub(crate) fn of(req: &Request) -> Option<Conn> {
    req.extensions().get::<ConnectInfo<Conn>>().map(|ConnectInfo(conn)| conn.clone())
}

impl Connected<IncomingStream<'_, Accept>> for Conn {
    fn connect_info(stream: IncomingStream<'_, Accept>) -> Conn {
        stream.io().conn.clone()
    }
}

/// Accepts connections for hyper, with the options of [`configure_socket`].
pub(crate) struct Accept {
    pub listener: TcpListener,
    pub cfg: ServerConfig,
    pub counters: Arc<ConnCounters>,
    /// Since when the server closes.
    pub closing: Arc<OnceLock<Instant>>,
}

impl Listener for Accept {
    type Io = Io;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Io, SocketAddr) {
        // axum's own accept, which outlives a failed one.
        let (tcp, addr) = Listener::accept(&mut self.listener).await;
        configure_socket(&tcp, &self.cfg, &self.counters);
        let conn = Conn(Arc::new(Shared::new(tcp)));
        (Io { conn, patience: self.cfg.client_timeout, closing: self.closing.clone(), moved: Instant::now(), alarm: None }, addr)
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }
}

/// Applies the socket options of `cfg` to an accepted connection.
pub fn configure_socket(tcp: &TcpStream, cfg: &ServerConfig, counters: &ConnCounters) {
    counters.accepted.fetch_add(1, Ordering::Relaxed);
    if cfg.tcp_nodelay {
        match tcp.set_nodelay(true).and_then(|_| tcp.nodelay()) {
            Ok(true) => {
                counters.nodelay.fetch_add(1, Ordering::Relaxed);
            }
            Ok(false) => tracing::warn!("TCP_NODELAY did not stick on an accepted connection"),
            Err(e) => tracing::warn!("cannot set TCP_NODELAY: {e}"),
        }
    }
    if let Err(e) = watch_for_silence(tcp, cfg.client_timeout) {
        tracing::warn!("cannot set the timeouts of an accepted connection: {e}");
    }
}

/// Has the kernel notice what a program cannot: a client whose machine or network is gone. It is
/// asked for a sign of life when it says nothing (a request waiting for its answer sends nothing
/// either way), and the connection fails once `timeout` passes without an answer, or without the
/// client taking anything of what is there for it.
fn watch_for_silence(tcp: &TcpStream, timeout: Option<Duration>) -> io::Result<()> {
    let socket = SockRef::from(tcp);
    #[cfg(target_os = "linux")]
    socket.set_tcp_notsent_lowat(UNSENT_BYTES)?;
    let Some(timeout) = timeout else { return Ok(()) };
    // Asked for the first time after half of it, then three times more; the kernel counts seconds,
    // and no more than this many. Of the other limit it takes 31 bits of milliseconds.
    let seconds = |d: Duration| Duration::from_secs(d.as_secs().clamp(1, 32_767));
    socket.set_tcp_keepalive(&TcpKeepalive::new().with_time(seconds(timeout / 2)).with_interval(seconds(timeout / 6)).with_retries(3))?;
    #[cfg(target_os = "linux")]
    socket.set_tcp_user_timeout(Some(timeout.min(Duration::from_millis(i32::MAX as u64))))?;
    Ok(())
}

/// hyper's end of a connection.
pub(crate) struct Io {
    conn: Conn,
    /// [`ServerConfig::client_timeout`].
    patience: Option<Duration>,
    closing: Arc<OnceLock<Instant>>,
    /// When the client last sent or took something.
    moved: Instant,
    /// Goes off at the [`Io::deadline`].
    alarm: Option<Pin<Box<Sleep>>>,
}

impl Io {
    fn tcp(&self) -> &TcpStream {
        &self.conn.0.tcp
    }

    /// `bytes` have come from the client.
    fn heard(&mut self, bytes: &[u8]) {
        self.moved = Instant::now();
        // Empty lines may go before a request, and are no part of it. What comes while a request is being
        // answered belongs to the next: hyper has a look at that, and at the socket again, when the answer
        // is written.
        if bytes.iter().any(|b| !b"\r\n".contains(b)) {
            self.conn.0.arriving.store(true, Ordering::SeqCst);
        }
    }

    /// By when the client must have sent something more. One that is not in the middle of a request need
    /// not send anything.
    fn deadline(&self) -> Option<Instant> {
        if !self.conn.0.arriving.load(Ordering::SeqCst) {
            return None;
        }
        let patient = self.patience.and_then(|patience| self.moved.checked_add(patience));
        let closing = self.closing.get().map(|&since| since + LAST_CHANCE);
        patient.into_iter().chain(closing).min()
    }

    /// There is nothing to read: an error if the client is late with it.
    fn poll_late(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let Some(deadline) = self.deadline() else {
            self.alarm = None;
            return Poll::Pending;
        };
        let alarm = self.alarm.get_or_insert_with(|| Box::pin(tokio::time::sleep_until(deadline)));
        if alarm.deadline() != deadline {
            alarm.as_mut().reset(deadline);
        }
        ready!(alarm.as_mut().poll(cx));
        self.conn.0.late.store(true, Ordering::SeqCst);
        Poll::Ready(Err(io::ErrorKind::TimedOut.into()))
    }
}

impl AsyncRead for Io {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        loop {
            let Poll::Ready(ready) = self.tcp().poll_read_ready(cx) else { return self.poll_late(cx) };
            ready?;
            match self.conn.0.call(|tcp| tcp.try_read(buf.initialize_unfilled())) {
                Ok(n) => {
                    self.heard(&buf.initialize_unfilled()[..n]);
                    buf.advance(n);
                    return Poll::Ready(Ok(()));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Poll::Ready(Err(e)),
            }
        }
    }
}

impl Io {
    fn poll_send(&mut self, cx: &mut Context<'_>, send: impl Fn(&TcpStream) -> io::Result<usize>) -> Poll<io::Result<usize>> {
        let shared = &self.conn.0;
        let aborted = || shared.aborted.load(Ordering::SeqCst).then(|| io::Error::from(io::ErrorKind::ConnectionAborted));
        loop {
            if let Some(e) = aborted() {
                return Poll::Ready(Err(e));
            }
            let Poll::Ready(ready) = shared.tcp.poll_write_ready(cx) else {
                *shared.writer.lock().unwrap() = Some(cx.waker().clone());
                // Aborted between the look above and the line above: nobody would wake this.
                return aborted().map_or(Poll::Pending, |e| Poll::Ready(Err(e)));
            };
            ready?;
            match shared.call(&send) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                sent => {
                    self.moved = Instant::now();
                    return Poll::Ready(sent);
                }
            }
        }
    }
}

impl AsyncWrite for Io {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        self.poll_send(cx, |tcp| tcp.try_write(buf))
    }

    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[IoSlice<'_>]) -> Poll<io::Result<usize>> {
        self.poll_send(cx, |tcp| tcp.try_write_vectored(bufs))
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        // Nothing is buffered above the kernel.
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(SockRef::from(self.tcp()).shutdown(Shutdown::Write))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far more than anything here takes; what is not over by then is stuck.
    const STUCK: Duration = Duration::from_secs(60);

    #[tokio::test]
    async fn an_accepted_socket_has_the_options_of_the_configuration() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let counters = Arc::new(ConnCounters::default());
        let cfg = |client_timeout| ServerConfig { client_timeout, ..Default::default() };
        let mut accept = Accept { listener, cfg: cfg(Some(Duration::from_secs(30))), counters: counters.clone(), closing: Arc::default() };
        let (_client, (io, _)) = tokio::join!(TcpStream::connect(addr), Listener::accept(&mut accept));
        let s = SockRef::from(io.tcp());
        assert!(s.tcp_nodelay().unwrap() && s.keepalive().unwrap());
        assert_eq!((counters.accepted.load(Ordering::Relaxed), counters.nodelay.load(Ordering::Relaxed)), (1, 1));
        #[cfg(target_os = "linux")]
        {
            assert_eq!((s.tcp_keepalive_time().unwrap(), s.tcp_keepalive_interval().unwrap()), (Duration::from_secs(15), Duration::from_secs(5)));
            assert_eq!(s.tcp_user_timeout().unwrap(), Some(Duration::from_secs(30)));
            assert_eq!(s.tcp_notsent_lowat().unwrap(), UNSENT_BYTES);
        }
        // Without a limit nothing times out, and a limit the kernel cannot count is no error.
        accept.cfg = cfg(None);
        let (_client, (io, _)) = tokio::join!(TcpStream::connect(addr), Listener::accept(&mut accept));
        assert!(!SockRef::from(io.tcp()).keepalive().unwrap());
        for limit in [Duration::from_millis(40), Duration::from_secs(400_000), Duration::MAX] {
            watch_for_silence(io.tcp(), Some(limit)).unwrap_or_else(|e| panic!("{limit:?}: {e}"));
            assert!(SockRef::from(io.tcp()).keepalive().unwrap());
        }
    }

    #[tokio::test]
    async fn a_client_has_left_when_it_closed_and_not_when_it_sent_more() {
        use tokio::io::AsyncWriteExt;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut accept = Accept { listener, cfg: ServerConfig::default(), counters: Arc::default(), closing: Arc::default() };
        let (client, (io, _)) = tokio::join!(TcpStream::connect(addr), Listener::accept(&mut accept));
        let (mut client, conn) = (client.unwrap(), io.conn.clone());
        let within = |ms| Duration::from_millis(ms);
        assert!(tokio::time::timeout(within(50), conn.left()).await.is_err(), "it is there and says nothing");
        // Bytes nobody reads: they keep the socket readable, and say nothing about the client.
        client.write_all(b"\r\n").await.unwrap();
        assert!(tokio::time::timeout(within(500), conn.left()).await.is_err(), "it is there and sent more");
        drop(client);
        tokio::time::timeout(STUCK, conn.left()).await.expect("it closed the connection");
        tokio::time::timeout(within(100), conn.left()).await.expect("and that is final");
    }

    /// The kernel says once why a connection ended: to hyper, when that writes, or to whoever asks.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_client_the_kernel_gave_up_has_timed_out_and_one_that_closed_has_not() {
        use tokio::io::AsyncWriteExt;
        let within = |ms| Duration::from_millis(ms);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut accept = Accept { listener, cfg: ServerConfig::default(), counters: Arc::default(), closing: Arc::default() };
        let block = vec![b'x'; 64 << 10];
        for (closes, hyper_writes) in [(false, true), (false, false), (true, true), (true, false)] {
            // Of one that closes the server hears long before the limit.
            let limit = if closes { STUCK } else { within(300) };
            accept.cfg.client_timeout = Some(limit);
            let since = Instant::now();
            let (client, (mut io, _)) = tokio::join!(TcpStream::connect(addr), Listener::accept(&mut accept));
            let (mut client, conn) = (client.ok(), io.conn.clone());
            while let Ok(Ok(())) = tokio::time::timeout(within(50), io.write_all(&block)).await {}
            assert!(!conn.timed_out() || since.elapsed() > limit, "it has read nothing, but not for long");
            if closes {
                client = None;
            }
            let ended = async {
                if hyper_writes {
                    while io.write_all(&block).await.is_ok() {}
                } else {
                    conn.left().await;
                }
            };
            tokio::time::timeout(STUCK / 2, ended).await.expect("the connection is still there");
            for _ in 0..2 {
                assert_eq!(conn.timed_out(), !closes, "closes: {closes}, hyper writes: {hyper_writes}");
            }
            drop(client);
        }
    }

    #[tokio::test]
    async fn an_aborted_connection_is_reset_and_wakes_whoever_was_writing_to_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut accept = Accept { listener, cfg: ServerConfig::default(), counters: Arc::default(), closing: Arc::default() };
        let (client, (mut io, _)) = tokio::join!(TcpStream::connect(addr), Listener::accept(&mut accept));
        let (mut client, conn) = (client.unwrap(), io.conn.clone());
        // The client does not read: the writer gets stuck.
        let writer = tokio::spawn(async move {
            let block = vec![b'x'; 64 << 10];
            loop {
                if let Err(e) = io.write_all(&block).await {
                    return e;
                }
            }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!writer.is_finished());
        conn.abort();
        // The client reads on before the socket is closed: it must not take what it finds for the
        // whole answer.
        let reader = tokio::spawn(async move { client.read_to_end(&mut vec![]).await.map_err(|e| e.kind()) });
        let e = tokio::time::timeout(STUCK, writer).await.expect("the writer is still waiting").unwrap();
        assert_eq!(e.kind(), io::ErrorKind::ConnectionAborted, "{e}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!reader.is_finished(), "the connection ended in an orderly way");
        drop(conn);
        let ended = tokio::time::timeout(STUCK, reader).await.expect("the connection is still open").unwrap();
        assert_eq!(ended, Err(io::ErrorKind::ConnectionReset));
    }
}

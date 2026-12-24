//! What the tests of the routes share: a source that a test speaks for, a server for it, and a viewer that reads
//! the stream byte by byte as it comes over the connection.
#![allow(dead_code)]
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::ConnectInfo;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::serve::Listener;
use axum::{Extension, Router};
use sparkplug_dashboard::{router, router_counted, Access, Counters, DebugPage, Event, ExpertQuery, Readiness, Resolution, Source, Subscription};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, DuplexStream};
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::{broadcast, mpsc, watch, Notify};
use tower::ServiceExt;

pub mod schema;

pub const MS: Duration = Duration::from_millis(1);
/// Longer than anything takes, however busy the machine is.
pub const STUCK: Duration = Duration::from_secs(30);

/// A source that says what a test tells it to.
pub struct Script {
    frames: Mutex<Option<watch::Sender<Arc<str>>>>,
    events: Mutex<Option<broadcast::Sender<Event>>>,
    /// The same events for whoever is `abroad`, of a type that is not this crate's.
    theirs: Mutex<Option<broadcast::Sender<(&'static str, String)>>>,
    pub abroad: AtomicBool,
    state: Mutex<(u64, &'static str)>,
    pub guards: Arc<AtomicUsize>,
    pub counted: Mutex<Option<ExpertQuery>>,
    pub ready: Mutex<Readiness>,
    /// A bundle waits for this, if there is one.
    pub gate: Mutex<Option<Arc<Notify>>>,
    pub broken: Mutex<bool>,
    /// While it is set nothing that is asked gets an answer: the thread that asks stands still.
    pub still: AtomicBool,
    /// How many ask now, and the most there ever were at a time.
    asking: AtomicUsize,
    pub most: AtomicUsize,
    /// Bytes that a history and a bundle have besides.
    pub pad: AtomicUsize,
}

struct Guard(Arc<AtomicUsize>);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// A frame of the size it has with eight streams.
pub fn frame(seq: u64, state: &str) -> String {
    format!(r#"{{"seq":{seq},"state":"{state}","pad":"{}"}}"#, "x".repeat(7_000))
}

impl Script {
    pub fn new() -> Arc<Script> {
        Arc::new(Script {
            // As a sampler that has made none yet.
            frames: Mutex::new(Some(watch::channel(Arc::from("")).0)),
            events: Mutex::new(Some(broadcast::channel(256).0)),
            theirs: Mutex::new(Some(broadcast::channel(256).0)),
            abroad: AtomicBool::new(false),
            state: Mutex::new((0, "busy")),
            guards: Arc::default(),
            counted: Mutex::default(),
            ready: Mutex::new(Readiness { ready: true, reasons: vec![], queued: 2, active: 1 }),
            gate: Mutex::default(),
            broken: Mutex::default(),
            still: AtomicBool::new(false),
            asking: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
            pad: AtomicUsize::new(0),
        })
    }

    /// Publishes the next frame, and says its number.
    pub fn publish(&self) -> u64 {
        let (seq, state) = {
            let mut s = self.state.lock().unwrap();
            s.0 += 1;
            *s
        };
        self.frames.lock().unwrap().as_ref().unwrap().send_replace(frame(seq, state).into());
        seq
    }

    pub fn say(&self, name: &'static str, data: &str) {
        let _ = self.events.lock().unwrap().as_ref().unwrap().send(Event { name, data: data.into() });
        let _ = self.theirs.lock().unwrap().as_ref().unwrap().send((name, data.to_owned()));
    }

    /// The state in every frame and snapshot from now on.
    pub fn becomes(&self, state: &'static str) {
        self.state.lock().unwrap().1 = state;
    }

    /// The number of the last frame, as if there had been so many.
    pub fn counts_from(&self, seq: u64) {
        self.state.lock().unwrap().0 = seq;
    }

    /// As a sampler whose thread is gone.
    pub fn vanish(&self) {
        *self.frames.lock().unwrap() = None;
        *self.events.lock().unwrap() = None;
        *self.theirs.lock().unwrap() = None;
    }

    /// Every question comes through here.
    fn asked(&self) {
        self.most.fetch_max(self.asking.fetch_add(1, SeqCst) + 1, SeqCst);
        // Not for ever: a test for which nothing else goes on now has to fail, and not to hang.
        let since = std::time::Instant::now();
        while self.still.load(SeqCst) {
            std::thread::sleep(MS);
            if since.elapsed() > STUCK {
                self.still.store(false, SeqCst);
            }
        }
        self.asking.fetch_sub(1, SeqCst);
    }

    /// Whether somebody asks now.
    pub fn is_asked(&self) -> bool {
        self.asking.load(SeqCst) > 0
    }

    pub fn viewers(&self) -> usize {
        self.guards.load(SeqCst)
    }

    /// How many listen to the events of the other type.
    pub fn listeners(&self) -> usize {
        self.theirs.lock().unwrap().as_ref().unwrap().receiver_count()
    }
}

impl Source for Script {
    fn snapshot(&self) -> Arc<str> {
        self.asked();
        let (seq, state) = *self.state.lock().unwrap();
        format!(r#"{{"schema":1,"build":{{"git_sha":"6d795e7"}},"frame":{}}}"#, frame(seq, state)).into()
    }

    fn subscribe(&self) -> Subscription {
        self.guards.fetch_add(1, SeqCst);
        Subscription {
            frames: self.frames.lock().unwrap().as_ref().unwrap().subscribe(),
            events: if self.abroad.load(SeqCst) {
                Event::passed_on(self.theirs.lock().unwrap().as_ref().unwrap().subscribe(), |(name, data)| Event { name, data: data.into() })
            } else {
                self.events.lock().unwrap().as_ref().unwrap().subscribe()
            },
            guard: Box::new(Guard(self.guards.clone())),
        }
    }

    fn history(&self, res: Resolution) -> Arc<str> {
        self.asked();
        let pad = " ".repeat(self.pad.load(SeqCst));
        format!(r#"{{"schema":1,"res_s":{}}}{pad}"#, if res == Resolution::Second { 1 } else { 60 }).into()
    }

    fn experts(&self, q: ExpertQuery) -> Option<Arc<str>> {
        self.asked();
        *self.counted.lock().unwrap() = Some(q);
        (!*self.broken.lock().unwrap()).then(|| r#"{"schema":1,"experts":512}"#.into())
    }

    fn debug(&self, what: DebugPage) -> Option<String> {
        self.asked();
        (what != DebugPage::Request(404)).then(|| format!(r#"{{"page":"{what:?}"}}"#))
    }

    fn ready(&self) -> Readiness {
        self.asked();
        self.ready.lock().unwrap().clone()
    }

    fn bundle(&self) -> Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send>> {
        let (gate, broken, pad) = (self.gate.lock().unwrap().clone(), *self.broken.lock().unwrap(), self.pad.load(SeqCst));
        Box::pin(async move {
            if let Some(gate) = gate {
                let _ = tokio::time::timeout(STUCK, gate.notified()).await;
            }
            if broken {
                return Err(io::Error::other("/home/somebody/.local/state is full"));
            }
            Ok([&b"\x1f\x8bbundle"[..], &vec![0; pad]].concat())
        })
    }
}

/// Somebody on this machine.
pub fn here() -> ConnectInfo<SocketAddr> {
    ConnectInfo(([127, 0, 0, 1], 50_000).into())
}

/// Asks the routes without a connection, as somebody on this machine. `localhost` is the host unless `headers` name another.
pub async fn ask(app: &Router, method: &str, uri: &str, headers: &[(&str, &str)]) -> (StatusCode, HeaderMap, Bytes) {
    ask_from(app, Some(here()), method, uri, headers).await
}

/// [`ask`] of somebody elsewhere, or nobody knows where.
pub async fn ask_from(
    app: &Router,
    peer: Option<ConnectInfo<SocketAddr>>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, HeaderMap, Bytes) {
    let mut req = Request::builder().method(method).uri(uri);
    if let Some(peer) = peer {
        req = req.extension(peer);
    }
    if !headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("host")) {
        req = req.header(header::HOST, "localhost:8000");
    }
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    let answer = app.clone().oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
    let (parts, body) = answer.into_parts();
    (parts.status, parts.headers, to_bytes(body, 1 << 20).await.unwrap())
}

pub async fn get(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Bytes) {
    ask(app, "GET", uri, &[]).await
}

/// The error of an answer: its code and message.
pub fn error(body: &[u8]) -> (String, String) {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(body)));
    let field = |name: &str| v["error"][name].as_str().unwrap_or_default().to_owned();
    assert!(!field("type").is_empty() && v["error"].get("param").is_some(), "{v}");
    (field("code"), field("message"))
}

/// Connections in memory, for a clock that moves only when nothing else does.
pub struct Wire(mpsc::UnboundedReceiver<DuplexStream>);

impl Listener for Wire {
    type Io = DuplexStream;
    type Addr = ();

    async fn accept(&mut self) -> (DuplexStream, ()) {
        match self.0.recv().await {
            Some(io) => (io, ()),
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<()> {
        Ok(())
    }
}

/// A server whose connections hold `room` bytes that the viewer has not read.
pub struct InMemory {
    connect: mpsc::UnboundedSender<DuplexStream>,
    room: usize,
    pub counters: Arc<Counters>,
}

impl InMemory {
    pub fn serve(script: &Arc<Script>, access: Access, room: usize) -> InMemory {
        let (connect, wire) = mpsc::unbounded_channel();
        let counters = Arc::<Counters>::default();
        let app: Router = router_counted(script.clone(), access, counters.clone());
        tokio::spawn(async move { axum::serve(Wire(wire), app.layer(Extension(here()))).await });
        InMemory { connect, room, counters }
    }

    pub async fn view(&self, uri: &str) -> Viewer<DuplexStream> {
        let (here, there) = tokio::io::duplex(self.room);
        self.connect.send(there).unwrap();
        Viewer::open(here, uri).await
    }
}

/// A server on a real port. The kernel holds little for a connection, so that a viewer who does not read is noticed.
pub async fn serve(script: &Arc<Script>, access: Access) -> SocketAddr {
    let socket = TcpSocket::new_v4().unwrap();
    socket.set_send_buffer_size(8 << 10).unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let listener = socket.listen(64).unwrap();
    let addr = listener.local_addr().unwrap();
    let app: Router = router(script.clone(), access);
    tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await });
    addr
}

pub async fn connect(addr: SocketAddr) -> TcpStream {
    let socket = TcpSocket::new_v4().unwrap();
    socket.set_recv_buffer_size(8 << 10).unwrap();
    socket.connect(addr).await.unwrap()
}

/// One event as it came.
#[derive(Debug, Clone, PartialEq)]
pub struct Got {
    pub name: String,
    pub id: Option<u64>,
    pub data: String,
}

/// The reading end of a stream.
pub struct Viewer<T> {
    io: T,
    /// Bytes of the connection that are not understood yet.
    raw: Vec<u8>,
    /// The body, without the chunks it came in.
    body: String,
    pub head: String,
    ended: bool,
}

impl<T: AsyncRead + AsyncWrite + Unpin> Viewer<T> {
    pub async fn open(mut io: T, uri: &str) -> Viewer<T> {
        io.write_all(format!("GET {uri} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes()).await.unwrap();
        let mut v = Viewer { io, raw: vec![], body: String::new(), head: String::new(), ended: false };
        while v.head.is_empty() {
            assert!(v.read().await, "closed before the head of the answer");
            if let Some(at) = v.raw.windows(4).position(|w| w == b"\r\n\r\n") {
                v.head = String::from_utf8(v.raw.drain(..at + 4).collect()).unwrap().to_ascii_lowercase();
            }
        }
        v
    }

    pub fn status(&self) -> u16 {
        self.head.split(' ').nth(1).unwrap().parse().unwrap()
    }

    /// Takes what there is from the connection; false once it is closed.
    async fn read(&mut self) -> bool {
        let mut buf = [0u8; 4096];
        let n = tokio::time::timeout(STUCK, self.io.read(&mut buf)).await.expect("nothing comes any more").unwrap_or(0);
        self.raw.extend_from_slice(&buf[..n]);
        n > 0
    }

    /// Moves whole chunks from `raw` to `body`.
    fn unpack(&mut self) {
        while let Some(line) = self.raw.windows(2).position(|w| w == b"\r\n") {
            let size = usize::from_str_radix(std::str::from_utf8(&self.raw[..line]).unwrap(), 16).unwrap();
            if self.raw.len() < line + 2 + size + 2 {
                return;
            }
            self.body.push_str(std::str::from_utf8(&self.raw[line + 2..line + 2 + size]).unwrap());
            self.raw.drain(..line + 2 + size + 2);
            self.ended |= size == 0;
        }
    }

    /// The next event; `None` once the response has ended in the way it should.
    pub async fn next(&mut self) -> Option<Got> {
        loop {
            self.unpack();
            if let Some(end) = self.body.find("\n\n") {
                let text: String = self.body.drain(..end + 2).collect();
                let field = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)).map(str::to_owned);
                return Some(Got { name: field("event: ").unwrap(), id: field("id: ").map(|id| id.parse().unwrap()), data: field("data: ").unwrap() });
            }
            if self.ended {
                return None;
            }
            assert!(self.read().await, "the connection broke off in the middle of the response");
        }
    }

    /// The next event has to be this one.
    pub async fn expect(&mut self, name: &str, id: Option<u64>) -> Got {
        let got = self.next().await.unwrap_or_else(|| panic!("the stream ended before {name}"));
        assert_eq!((got.name.as_str(), got.id), (name, id));
        got
    }

    /// Waits until the server has closed the connection, with nothing more to say.
    pub async fn closed(mut self) {
        assert_eq!(self.next().await, None);
        assert!(!self.read().await, "the connection stays open");
    }
}

/// Waits until something holds.
pub async fn until(what: &str, holds: impl Fn() -> bool) {
    let since = std::time::Instant::now();
    while !holds() {
        assert!(since.elapsed() < STUCK, "never: {what}");
        tokio::time::sleep(MS).await;
    }
}

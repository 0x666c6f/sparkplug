//! A blocking HTTP/1.1 client over `std::net`, just enough to drive an OpenAI-compatible server:
//! GET, POST with a JSON body, and a POST whose answer is read as server-sent events with the
//! arrival time of each. One connection per request (`Connection: close`), plain HTTP only — put
//! an SSH tunnel or a local TLS-terminating proxy in front of an `https` server.
//!
//! A connection is opened before its request is written ([`Endpoint::connect`]), so the streams of
//! one benchmark pass can all be connected before a barrier releases them together: the TCP
//! handshake is then outside every timed interval.
//!
//! A request may stay silent for its timeout, and only an answer breaks the silence: on an event
//! stream the `data:` events do, the `: keep-alive` comments a server sends while a request waits
//! do not. A request the server never starts therefore ends in an error, however alive its
//! connection looks.
use std::cell::Cell;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Where requests go: `http://host:port`, a path prefix, and the bearer token if the server wants one.
#[derive(Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub host: String,
    pub port: u16,
    /// A path prefix (`/proxy` for `http://host/proxy`); a trailing `/v1` is dropped, since every
    /// path asked for starts with it.
    pub base: String,
    pub api_key: Option<String>,
}

/// The key never reaches a log line, a report or a panic message.
impl fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Endpoint").field("url", &self.url()).field("api_key", &self.api_key.as_ref().map(|_| "<set>")).finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpError {
    Connect(String),
    Io(String),
    Protocol(String),
    /// The server answered with a status other than 200.
    Status {
        status: u16,
        body: String,
    },
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HttpError::Connect(m) => write!(f, "cannot connect: {m}"),
            HttpError::Io(m) => write!(f, "I/O: {m}"),
            HttpError::Protocol(m) => write!(f, "not HTTP as expected: {m}"),
            HttpError::Status { status, body } => write!(f, "HTTP {status}: {}", body.chars().take(400).collect::<String>()),
        }
    }
}

impl std::error::Error for HttpError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// How an event stream ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseEnd {
    /// `data: [DONE]`.
    Done,
    /// The server closed the stream without `[DONE]`.
    Closed,
    /// The callback asked to stop: the socket was shut down mid-stream.
    HungUp,
}

/// What a streamed request returns: how it ended and when its bytes were handed to the socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseOutcome {
    pub end: SseEnd,
    pub sent: Instant,
}

fn io_err(e: io::Error) -> HttpError {
    if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
        HttpError::Io("timed out waiting for the server".into())
    } else {
        HttpError::Io(e.to_string())
    }
}

impl Endpoint {
    /// `http://HOST[:PORT][/PREFIX]`, or `HOST:PORT`.
    pub fn parse(url: &str, api_key: Option<String>) -> Result<Endpoint, String> {
        let rest = match url.split_once("://") {
            Some(("http", rest)) => rest,
            Some((scheme, _)) => return Err(format!("{url}: only http:// is spoken here, not {scheme}:// (use an SSH tunnel or a local proxy)")),
            None => url,
        };
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        let port_of = |p: &str| p.parse::<u16>().map_err(|_| format!("{url}: {p:?} is not a port"));
        let (host, port) = match authority.strip_prefix('[') {
            // An IPv6 literal.
            Some(v6) => match v6.split_once(']') {
                Some((h, "")) => (h, 80),
                Some((h, tail)) => (h, port_of(tail.strip_prefix(':').unwrap_or(tail))?),
                None => return Err(format!("{url}: unclosed '['")),
            },
            None => match authority.rsplit_once(':') {
                Some((h, p)) => (h, port_of(p)?),
                None => (authority, 80),
            },
        };
        if host.is_empty() {
            return Err(format!("{url}: no host"));
        }
        let path = path.trim_end_matches('/');
        let path = path.strip_suffix("v1").map_or(path, |p| p.trim_end_matches('/'));
        let base = if path.is_empty() { String::new() } else { format!("/{path}") };
        Ok(Endpoint { host: host.to_string(), port, base, api_key })
    }

    /// `host:port`, an IPv6 literal in brackets.
    fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// The URL without the key, as reports show it.
    pub fn url(&self) -> String {
        format!("http://{}{}", self.authority(), self.base)
    }

    /// Opens the TCP connection a request will use. `timeout` bounds the connect, every write and
    /// the silence before and inside the answer.
    pub fn connect(&self, timeout: Duration) -> Result<Connection, HttpError> {
        let addrs = (self.host.as_str(), self.port).to_socket_addrs().map_err(|e| HttpError::Connect(format!("{}: {e}", self.authority())))?;
        let mut last = format!("{} resolves to no address", self.authority());
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(10))) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    s.set_write_timeout(Some(timeout)).map_err(io_err)?;
                    return Ok(Connection { stream: s, ep: self.clone(), timeout });
                }
                Err(e) => last = format!("{addr}: {e}"),
            }
        }
        Err(HttpError::Connect(last))
    }

    pub fn get(&self, path: &str, timeout: Duration) -> Result<Response, HttpError> {
        self.connect(timeout)?.request("GET", path, None)
    }

    pub fn post_json(&self, path: &str, body: &str, timeout: Duration) -> Result<Response, HttpError> {
        self.connect(timeout)?.request("POST", path, Some(body))
    }
}

/// One open connection, good for one request.
pub struct Connection {
    stream: TcpStream,
    ep: Endpoint,
    timeout: Duration,
}

/// How long an answer may stay silent, counted from the last thing that broke the silence.
struct Silence {
    limit: Duration,
    since: Cell<Instant>,
}

impl Silence {
    fn broken(&self) {
        self.since.set(Instant::now());
    }
}

/// The socket under a [`Silence`]: every read waits for what is left of it and no longer, so bytes
/// that say nothing — a comment, a line sent byte by byte — buy a stalled answer no time.
struct Timed {
    stream: TcpStream,
    silence: Rc<Silence>,
    /// Any byte breaks the silence: the answer comes in one piece, not as events.
    any_byte: bool,
}

impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.silence.limit.saturating_sub(self.silence.since.get().elapsed());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        let n = self.stream.read(buf)?;
        if self.any_byte {
            self.silence.broken();
        }
        Ok(n)
    }
}

enum BodyKind {
    Chunked,
    Sized,
    UntilClose,
}

/// A response body, decoded from its transfer encoding.
struct Body<R> {
    r: R,
    kind: BodyKind,
    /// Bytes left in the current chunk, or in the whole body.
    left: u64,
    started: bool,
    done: bool,
}

impl<R: BufRead> Read for Body<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.kind {
            BodyKind::UntilClose => self.r.read(buf),
            BodyKind::Sized => {
                if self.left == 0 {
                    return Ok(0);
                }
                let want = buf.len().min(usize::try_from(self.left).unwrap_or(usize::MAX));
                let n = self.r.read(&mut buf[..want])?;
                if n == 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the connection closed inside a sized body"));
                }
                self.left -= n as u64;
                Ok(n)
            }
            BodyKind::Chunked => {
                if self.done {
                    return Ok(0);
                }
                if self.left == 0 {
                    let mut line = String::new();
                    if self.started {
                        // The CRLF that ends the previous chunk's data.
                        self.r.read_line(&mut line)?;
                        line.clear();
                    }
                    if self.r.read_line(&mut line)? == 0 {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ended inside a chunked body"));
                    }
                    let size = line.trim().split(';').next().unwrap_or("").trim();
                    self.left = u64::from_str_radix(size, 16).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size {size:?}")))?;
                    self.started = true;
                    if self.left == 0 {
                        self.done = true;
                        // Trailers, up to the blank line.
                        loop {
                            line.clear();
                            if self.r.read_line(&mut line)? == 0 || line.trim().is_empty() {
                                return Ok(0);
                            }
                        }
                    }
                }
                let want = buf.len().min(usize::try_from(self.left).unwrap_or(usize::MAX));
                let n = self.r.read(&mut buf[..want])?;
                if n == 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ended inside a chunk"));
                }
                self.left -= n as u64;
                Ok(n)
            }
        }
    }
}

/// The status line and headers of an answer, and its body still to be read.
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Body<BufReader<Timed>>,
    silence: Rc<Silence>,
}

impl Connection {
    /// Writes one request; returns when its last byte went to the socket.
    fn send(&mut self, method: &str, path: &str, body: Option<&str>, accept: &str) -> Result<Instant, HttpError> {
        let mut head = format!(
            "{method} {}{path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: {accept}\r\nUser-Agent: prod-bench/{}\r\n",
            self.ep.base,
            self.ep.authority(),
            env!("CARGO_PKG_VERSION")
        );
        if let Some(key) = &self.ep.api_key {
            head.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        if let Some(b) = body {
            head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
        }
        head.push_str("\r\n");
        let mut bytes = head.into_bytes();
        if let Some(b) = body {
            bytes.extend_from_slice(b.as_bytes());
        }
        self.stream.write_all(&bytes).map_err(io_err)?;
        self.stream.flush().map_err(io_err)?;
        Ok(Instant::now())
    }

    /// Reads the status line and the headers. The silence starts here, the request being sent;
    /// `any_byte` as in [`Timed`].
    fn answer(&self, any_byte: bool) -> Result<Answer, HttpError> {
        let silence = Rc::new(Silence { limit: self.timeout, since: Cell::new(Instant::now()) });
        let stream = self.stream.try_clone().map_err(io_err)?;
        let mut r = BufReader::new(Timed { stream, silence: silence.clone(), any_byte });
        let mut line = String::new();
        if r.read_line(&mut line).map_err(io_err)? == 0 {
            return Err(HttpError::Protocol("the server closed the connection without answering".into()));
        }
        let status: u16 = line
            .strip_prefix("HTTP/1.")
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .ok_or_else(|| HttpError::Protocol(format!("status line {:?}", line.trim_end())))?;
        let mut headers = vec![];
        loop {
            line.clear();
            if r.read_line(&mut line).map_err(io_err)? == 0 {
                return Err(HttpError::Protocol("the connection closed inside the headers".into()));
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                break;
            }
            if let Some((k, v)) = l.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        let get = |name: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str());
        let (kind, left) = if get("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
            (BodyKind::Chunked, 0)
        } else if let Some(n) = get("content-length").and_then(|v| v.parse::<u64>().ok()) {
            (BodyKind::Sized, n)
        } else {
            (BodyKind::UntilClose, 0)
        };
        silence.broken();
        Ok(Answer { status, headers, body: Body { r, kind, left, started: false, done: false }, silence })
    }

    /// One request, its whole answer read.
    pub fn request(mut self, method: &str, path: &str, body: Option<&str>) -> Result<Response, HttpError> {
        self.send(method, path, body, "application/json, text/plain")?;
        let mut a = self.answer(true)?;
        let mut bytes = vec![];
        a.body.read_to_end(&mut bytes).map_err(io_err)?;
        Ok(Response { status: a.status, headers: a.headers, body: bytes })
    }

    /// POSTs `body` and reads the answer as server-sent events: `on_event(data, arrival)` for the
    /// payload of each `data:` event, in order, until `[DONE]`, the end of the stream, or until it
    /// returns `false` (the client then hangs up). An event's arrival is the moment the blank line
    /// that completes it was read. Any status but 200 is an error carrying the body, and so is a
    /// stream without an event for the connection's timeout, whatever comments it carries.
    pub fn post_sse(mut self, path: &str, body: &str, on_event: &mut dyn FnMut(&str, Instant) -> bool) -> Result<SseOutcome, HttpError> {
        let sent = self.send("POST", path, Some(body), "text/event-stream")?;
        let a = self.answer(false)?;
        let silence = a.silence;
        let mut r = BufReader::new(a.body);
        if a.status != 200 {
            let mut text = String::new();
            let _ = r.read_to_string(&mut text);
            return Err(HttpError::Status { status: a.status, body: text });
        }
        let (mut data, mut line, mut pending) = (String::new(), String::new(), false);
        loop {
            line.clear();
            let n = r.read_line(&mut line).map_err(|e| match io_err(e) {
                HttpError::Io(m) if silence.since.get().elapsed() >= silence.limit => {
                    HttpError::Io(format!("{m}: no event for {} s, keep-alive comments aside", silence.limit.as_secs_f64()))
                }
                other => other,
            })?;
            if n == 0 {
                return Ok(SseOutcome { end: SseEnd::Closed, sent });
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                if pending {
                    let at = Instant::now();
                    silence.broken();
                    if data == "[DONE]" {
                        return Ok(SseOutcome { end: SseEnd::Done, sent });
                    }
                    if !on_event(&data, at) {
                        let _ = self.stream.shutdown(Shutdown::Both);
                        return Ok(SseOutcome { end: SseEnd::HungUp, sent });
                    }
                    data.clear();
                    pending = false;
                }
            } else if let Some(rest) = l.strip_prefix("data:") {
                if pending {
                    data.push('\n');
                }
                data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
                pending = true;
            }
            // Comments (`: keep-alive`) and the `event:`, `id:` and `retry:` fields carry nothing here.
        }
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A one-handler HTTP server for tests: each accepted connection is handed, with its request,
    //! to a closure that writes whatever bytes the test wants on the wire.
    use std::io::{BufRead, BufReader, Read};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;

    pub struct Request {
        pub line: String,
        pub headers: Vec<(String, String)>,
        pub body: String,
    }

    fn read_request(s: &TcpStream) -> Option<Request> {
        let mut r = BufReader::new(s.try_clone().ok()?);
        let mut line = String::new();
        if r.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let mut headers = vec![];
        loop {
            let mut h = String::new();
            if r.read_line(&mut h).ok()? == 0 || h.trim().is_empty() {
                break;
            }
            let (k, v) = h.trim().split_once(':')?;
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
        let len: usize = headers.iter().find(|(k, _)| k == "content-length").and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
        let mut body = vec![0u8; len];
        r.read_exact(&mut body).ok()?;
        Some(Request { line: line.trim().to_string(), headers, body: String::from_utf8_lossy(&body).into_owned() })
    }

    /// Serves until the test process ends; returns `http://127.0.0.1:PORT`.
    pub fn serve(handler: impl Fn(Request, TcpStream) + Send + Sync + 'static) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let handler = Arc::new(handler);
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let h = handler.clone();
                std::thread::spawn(move || {
                    if let Some(req) = read_request(&s) {
                        h(req, s);
                    }
                });
            }
        });
        url
    }

    /// A complete response with a `Content-Length`.
    pub fn sized(status: u16, content_type: &str, body: &str) -> String {
        format!("HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
    }

    /// `parts` as a chunked response, one chunk each.
    pub fn chunked(content_type: &str, parts: &[&str]) -> String {
        let mut out = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n\r\n");
        for p in parts {
            out.push_str(&format!("{:x}\r\n{p}\r\n", p.len()));
        }
        out.push_str("0\r\n\r\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{chunked, serve, sized};
    use super::*;
    use std::sync::mpsc;

    const T: Duration = Duration::from_secs(5);

    #[test]
    fn urls_parse_to_host_port_and_prefix() {
        let ep = |u: &str| Endpoint::parse(u, None).unwrap();
        assert_eq!((ep("http://127.0.0.1:18001").host.as_str(), ep("http://127.0.0.1:18001").port), ("127.0.0.1", 18001));
        assert_eq!(ep("http://localhost:8000/").base, "");
        assert_eq!(ep("http://localhost:8000/v1").base, "", "every path asked for starts with /v1");
        assert_eq!(ep("http://localhost:8000/proxy/v1/").base, "/proxy");
        assert_eq!(ep("spark:9").url(), "http://spark:9");
        assert_eq!(ep("http://spark").port, 80);
        assert!(Endpoint::parse("https://spark:443", None).unwrap_err().contains("only http://"));
        assert!(Endpoint::parse("http://spark:port", None).is_err());
        assert!(Endpoint::parse("http://:80", None).is_err());
        assert!(Endpoint::parse("http://[::1", None).is_err());
        assert_eq!(
            (ep("http://[::1]:8000/v1").host.as_str(), ep("http://[::1]:8000/v1").port, ep("http://[::1]").url()),
            ("::1", 8000, "http://[::1]:80".into())
        );
    }

    #[test]
    fn the_key_stays_out_of_debug_output() {
        let ep = Endpoint::parse("http://h:1", Some("sekrit".into())).unwrap();
        let shown = format!("{ep:?}");
        assert!(!shown.contains("sekrit") && shown.contains("<set>"), "{shown}");
    }

    #[test]
    fn get_sends_the_bearer_token_and_reads_a_sized_body() {
        let (tx, rx) = mpsc::channel();
        let url = serve(move |req, mut s| {
            tx.send((req.line, req.headers)).unwrap();
            s.write_all(sized(503, "application/json", "{\"status\":\"starting\"}").as_bytes()).unwrap();
        });
        let ep = Endpoint::parse(&format!("{url}/base"), Some("sekrit".into())).unwrap();
        let r = ep.get("/healthz", T).unwrap();
        assert_eq!((r.status, r.text().as_str(), r.header("content-type")), (503, "{\"status\":\"starting\"}", Some("application/json")));
        let (line, headers) = rx.recv().unwrap();
        assert_eq!(line, "GET /base/healthz HTTP/1.1");
        assert!(headers.contains(&("authorization".into(), "Bearer sekrit".into())), "{headers:?}");
    }

    #[test]
    fn post_carries_the_body_and_reads_until_close() {
        let url = serve(|req, mut s| {
            let ct = req.headers.iter().find(|(k, _)| k == "content-type").map(|(_, v)| v.clone()).unwrap_or_default();
            s.write_all(format!("HTTP/1.1 200 OK\r\n\r\nyou sent {} as {ct}", req.body).as_bytes()).unwrap();
        });
        let r = Endpoint::parse(&url, None).unwrap().post_json("/v1/chat/completions", "{\"a\":1}", T).unwrap();
        assert_eq!(r.text(), "you sent {\"a\":1} as application/json");
    }

    #[test]
    fn events_are_reassembled_across_chunks_and_end_at_done() {
        let url = serve(|_, mut s| {
            let parts = [
                ": keep-alive\n\n",
                "data: {\"a\"",
                ":1}\n\ndata: two\ndata: lines\n\n",
                "event: x\ndata:three\r\n\r\n",
                "data: [DONE]\n\n",
                "data: after\n\n",
            ];
            s.write_all(chunked("text/event-stream", &parts).as_bytes()).unwrap();
        });
        let (mut seen, t0) = (vec![], Instant::now());
        let out = Endpoint::parse(&url, None)
            .unwrap()
            .connect(T)
            .unwrap()
            .post_sse("/v1/chat/completions", "{}", &mut |data, at| {
                assert!(at >= t0);
                seen.push(data.to_string());
                true
            })
            .unwrap();
        assert_eq!(out.end, SseEnd::Done);
        assert!(out.sent >= t0);
        assert_eq!(seen, ["{\"a\":1}", "two\nlines", "three"]);
    }

    #[test]
    fn a_stream_without_done_is_closed_and_a_hang_up_closes_the_socket() {
        let (tx, rx) = mpsc::channel();
        let url = serve(move |req, mut s| {
            if req.body.contains("forever") {
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
                let mut n = 0u64;
                while s.write_all(b"data: tick\n\n").is_ok() {
                    n += 1;
                    std::thread::sleep(Duration::from_millis(1));
                }
                tx.send(n).unwrap();
            } else {
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: one\n\n").unwrap();
            }
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        let mut n = 0;
        let out = ep
            .connect(T)
            .unwrap()
            .post_sse("/x", "{}", &mut |_, _| {
                n += 1;
                true
            })
            .unwrap();
        assert_eq!((out.end, n), (SseEnd::Closed, 1));
        let mut ticks = 0;
        let out = ep
            .connect(T)
            .unwrap()
            .post_sse("/x", "{\"forever\":true}", &mut |_, _| {
                ticks += 1;
                ticks < 3
            })
            .unwrap();
        assert_eq!((out.end, ticks), (SseEnd::HungUp, 3));
        assert!(rx.recv_timeout(T).unwrap() >= 3, "the server saw the disconnect and stopped");
    }

    #[test]
    fn only_events_break_the_silence_of_a_stream() {
        let url = serve(|req, mut s| {
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
            let every = |ms: u64| std::thread::sleep(Duration::from_millis(ms));
            if req.body.contains("events") {
                // Slower as a whole than the timeout, never silent for as long.
                for _ in 0..6 {
                    every(100);
                    let _ = s.write_all(b": keep-alive\n\ndata: tick\n\n");
                }
                let _ = s.write_all(b"data: [DONE]\n\n");
            } else if req.body.contains("comments") {
                while s.write_all(b": keep-alive\n\n").is_ok() {
                    every(20);
                }
            } else {
                let _ = s.write_all(b"data: ");
                while s.write_all(b"x").is_ok() {
                    every(20);
                }
            }
        });
        // On a machine with more work than cores, the server's thread may not run for 0.4 s. A report
        // of that (`starved`) says nothing about events and comments, so the client asks again.
        let ask = |what: &str, starved: fn(&str) -> bool| {
            let mut tries = 0;
            loop {
                tries += 1;
                let (t0, mut n) = (Instant::now(), 0);
                let conn = Endpoint::parse(&url, None).unwrap().connect(Duration::from_millis(400)).unwrap();
                let r = conn.post_sse("/x", what, &mut |_, _| {
                    n += 1;
                    true
                });
                let r = r.map(|o| o.end);
                if tries == 20 || !matches!(&r, Err(HttpError::Io(m)) if starved(m)) {
                    return (r, n, t0.elapsed());
                }
            }
        };
        let (r, n, took) = ask("events", |m| m.starts_with("timed out"));
        assert_eq!((r, n), (Ok(SseEnd::Done), 6));
        assert!(took >= Duration::from_millis(600), "{took:?}");
        for what in ["comments", "one endless line"] {
            let (r, n, took) = ask(what, |m| m == "timed out waiting for the server");
            let Err(HttpError::Io(m)) = r else { panic!("{what}: {r:?}") };
            assert_eq!((m.as_str(), n), ("timed out waiting for the server: no event for 0.4 s, keep-alive comments aside", 0), "{what}");
            assert!(took >= Duration::from_millis(400) && took < T, "{what}: {took:?}");
        }
    }

    #[test]
    fn errors_name_what_went_wrong() {
        let url = serve(|req, mut s| {
            let answer = if req.line.contains("/slow") {
                std::thread::sleep(Duration::from_millis(600));
                sized(200, "text/plain", "late")
            } else if req.line.contains("/garbage") {
                "SMTP ready\r\n\r\n".to_string()
            } else if req.line.contains("/short") {
                "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc".to_string()
            } else {
                sized(429, "application/json", "{\"error\":{\"code\":\"queue_full\"}}")
            };
            let _ = s.write_all(answer.as_bytes());
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        let e = ep.connect(T).unwrap().post_sse("/v1/chat/completions", "{}", &mut |_, _| true).unwrap_err();
        assert_eq!(e, HttpError::Status { status: 429, body: "{\"error\":{\"code\":\"queue_full\"}}".into() });
        assert!(e.to_string().starts_with("HTTP 429: "));
        assert!(matches!(ep.get("/garbage", T), Err(HttpError::Protocol(_))));
        assert!(matches!(ep.get("/short", T), Err(HttpError::Io(_))), "a body shorter than its Content-Length is an error");
        assert_eq!(ep.get("/slow", Duration::from_millis(100)), Err(HttpError::Io("timed out waiting for the server".into())));
        let nobody = Endpoint { port: 1, ..ep };
        assert!(matches!(nobody.get("/healthz", T), Err(HttpError::Connect(_))));
    }
}

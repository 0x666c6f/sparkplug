//! A blocking HTTP/1.1 client, just enough to drive an OpenAI-compatible server from `bench
//! --url` and to ask a spawned `serve` for `/healthz` and `/metrics`: GET, POST with a JSON body,
//! and a POST whose response is read as server-sent events with the arrival time of each. One
//! connection per request (`Connection: close`), plain HTTP only, `std::net` and nothing else.
//!
//! A request may stay silent for its timeout, and only an answer breaks the silence: on an event
//! stream the `data:` events do, the `: keep-alive` comments a server sends while a request waits
//! do not. A request the server never starts therefore ends in an error, however alive its
//! connection looks.
use std::cell::Cell;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Where requests go: `http://host:port` and, if the server wants one, a bearer token.
#[derive(Debug, Clone, PartialEq)]
pub struct Endpoint {
    pub host: String,
    pub port: u16,
    /// A path prefix (`/proxy` for `http://host/proxy`); a trailing `/v1` is dropped, since the
    /// paths asked for start with it.
    pub base: String,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HttpError {
    Connect(String),
    Io(String),
    Protocol(String),
    /// The server answered with a status other than the one the caller needs.
    Status {
        status: u16,
        body: String,
    },
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HttpError::Connect(m) => write!(f, "cannot connect: {m}"),
            HttpError::Io(m) => write!(f, "I/O: {m}"),
            HttpError::Protocol(m) => write!(f, "not HTTP as expected: {m}"),
            HttpError::Status { status, body } => write!(f, "HTTP {status}: {}", body.chars().take(300).collect::<String>()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    #[cfg(test)]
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
    /// The callback asked to hang up: the socket was shut down mid-stream.
    HungUp,
}

enum BodyKind {
    Chunked,
    Sized,
    UntilClose,
}

/// The response body, decoded from its transfer encoding.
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
                let want = buf.len().min(self.left.min(usize::MAX as u64) as usize);
                let n = self.r.read(&mut buf[..want])?;
                if n == 0 && want > 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the body ended {} bytes before its Content-Length", self.left)));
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
                let want = buf.len().min(self.left.min(usize::MAX as u64) as usize);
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

/// What the client expects back, which decides what breaks the silence of the answer.
#[derive(Clone, Copy, PartialEq)]
enum Expect {
    /// One body, read whole.
    Whole,
    /// Server-sent events.
    Events,
}

/// A request sent and its answer read up to the body.
struct Exchange {
    /// The socket, to hang up on.
    stream: TcpStream,
    status: u16,
    headers: Vec<(String, String)>,
    body: Body<BufReader<Timed>>,
    silence: Rc<Silence>,
}

fn io_err(e: io::Error) -> HttpError {
    if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
        HttpError::Io("timed out waiting for the server".into())
    } else {
        HttpError::Io(e.to_string())
    }
}

impl Endpoint {
    /// `http://HOST[:PORT][/PREFIX]`. TLS is not spoken here: put a local proxy in front of an
    /// `https` server.
    pub fn parse(url: &str, api_key: Option<String>) -> Result<Endpoint, String> {
        let rest = match url.split_once("://") {
            Some(("http", rest)) => rest,
            Some((scheme, _)) => return Err(format!("{url}: only http:// is supported, not {scheme}://")),
            None => url,
        };
        let (authority, path) = rest.split_once('/').map_or((rest, ""), |(a, p)| (a, p));
        let port_of = |p: &str| p.parse::<u16>().map_err(|_| format!("{url}: {p:?} is not a port"));
        let (host, port) = match authority.strip_prefix('[').map(|a| a.split_once(']')) {
            // An IPv6 literal.
            Some(Some((h, tail))) => (h, if tail.is_empty() { 80 } else { port_of(tail.strip_prefix(':').unwrap_or(tail))? }),
            Some(None) => return Err(format!("{url}: unclosed '['")),
            None => match authority.rsplit_once(':') {
                Some((h, p)) => (h, port_of(p)?),
                None => (authority, 80),
            },
        };
        if host.is_empty() {
            return Err(format!("{url}: no host"));
        }
        let path = path.trim_end_matches('/');
        let path = if path == "v1" { "" } else { path.strip_suffix("/v1").unwrap_or(path).trim_end_matches('/') };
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

    pub fn url(&self) -> String {
        format!("http://{}{}", self.authority(), self.base)
    }

    fn connect(&self, timeout: Duration) -> Result<TcpStream, HttpError> {
        let addrs = (self.host.as_str(), self.port).to_socket_addrs().map_err(|e| HttpError::Connect(format!("{}:{}: {e}", self.host, self.port)))?;
        let mut last = format!("{}:{} resolves to no address", self.host, self.port);
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(5))) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    s.set_write_timeout(Some(timeout)).map_err(io_err)?;
                    return Ok(s);
                }
                Err(e) => last = format!("{addr}: {e}"),
            }
        }
        Err(HttpError::Connect(last))
    }

    /// Sends one request and reads the status line and the headers. The silence `timeout` allows
    /// starts when the request is sent, and again at the end of the headers.
    fn exchange(&self, method: &str, path: &str, body: Option<&str>, expect: Expect, timeout: Duration) -> Result<Exchange, HttpError> {
        let mut s = self.connect(timeout)?;
        let accept = if expect == Expect::Events { "text/event-stream" } else { "application/json, text/plain" };
        let mut req = format!(
            "{method} {}{path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: {accept}\r\nUser-Agent: sparkplug-bench\r\n",
            self.base,
            self.authority()
        );
        if let Some(key) = &self.api_key {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        if let Some(b) = body {
            req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes()).map_err(io_err)?;
        if let Some(b) = body {
            s.write_all(b.as_bytes()).map_err(io_err)?;
        }
        s.flush().map_err(io_err)?;
        let silence = Rc::new(Silence { limit: timeout, since: Cell::new(Instant::now()) });
        let stream = s.try_clone().map_err(io_err)?;
        let mut r = BufReader::new(Timed { stream, silence: silence.clone(), any_byte: expect == Expect::Whole });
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
        Ok(Exchange { stream: s, status, headers, body: Body { r, kind, left, started: false, done: false }, silence })
    }

    fn request(&self, method: &str, path: &str, body: Option<&str>, timeout: Duration) -> Result<Response, HttpError> {
        let mut x = self.exchange(method, path, body, Expect::Whole, timeout)?;
        let mut body = vec![];
        x.body.read_to_end(&mut body).map_err(io_err)?;
        Ok(Response { status: x.status, headers: x.headers, body })
    }

    pub fn get(&self, path: &str, timeout: Duration) -> Result<Response, HttpError> {
        self.request("GET", path, None, timeout)
    }

    pub fn post(&self, path: &str, body: &str, timeout: Duration) -> Result<Response, HttpError> {
        self.request("POST", path, Some(body), timeout)
    }

    /// POSTs `body` and reads the answer as server-sent events: `on_event(data, arrival)` for the
    /// payload of each `data:` event, in order, until `[DONE]`, the end of the stream, or until it
    /// returns `false` — the client then hangs up, which is how a disconnect is exercised. Any
    /// status but 200 is an error carrying the body, and so is a stream without an event for
    /// `timeout`, whatever comments it carries.
    pub fn post_sse(&self, path: &str, body: &str, timeout: Duration, on_event: &mut dyn FnMut(&str, Instant) -> bool) -> Result<SseEnd, HttpError> {
        let Exchange { stream: s, status, body: b, silence, .. } = self.exchange("POST", path, Some(body), Expect::Events, timeout)?;
        let mut r = BufReader::new(b);
        if status != 200 {
            let mut text = String::new();
            let _ = r.read_to_string(&mut text);
            return Err(HttpError::Status { status, body: text });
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
                return Ok(SseEnd::Closed);
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                if pending {
                    let at = Instant::now();
                    silence.broken();
                    if data == "[DONE]" {
                        return Ok(SseEnd::Done);
                    }
                    if !on_event(&data, at) {
                        let _ = s.shutdown(Shutdown::Both);
                        return Ok(SseEnd::HungUp);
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
            // Comment lines (`: keep-alive`) and the `event:`, `id:` and `retry:` fields carry nothing here.
        }
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A one-thread HTTP server for tests: each accepted connection is handed, with its request,
    //! to a closure that writes whatever bytes the test wants on the wire.
    use std::io::{BufRead, BufReader, Read};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;

    pub struct Request {
        pub line: String,
        pub headers: Vec<(String, String)>,
        pub body: String,
    }

    pub fn read_request(s: &TcpStream) -> Option<Request> {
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
        assert_eq!(ep("http://localhost:8000/v1").base, "", "the paths asked for start with /v1");
        assert_eq!(ep("http://localhost:8000/proxy/v1/").base, "/proxy");
        assert_eq!(ep("http://host/v1/").base, "");
        assert_eq!(ep("http://host/dev1").base, "/dev1");
        assert_eq!(ep("http://host/a/dev1/").base, "/a/dev1");
        assert_eq!(ep("http://host/a/dev1/v1").base, "/a/dev1");
        assert_eq!(ep("spark:9").url(), "http://spark:9");
        assert_eq!(ep("http://spark").port, 80);
        assert!(Endpoint::parse("https://spark:443", None).unwrap_err().contains("only http://"));
        assert!(Endpoint::parse("http://spark:port", None).is_err());
        assert!(Endpoint::parse("http://:80", None).is_err());
        assert_eq!(
            (ep("http://[::1]:8000/v1").host.as_str(), ep("http://[::1]:8000/v1").port, ep("http://[::1]").url()),
            ("::1", 8000, "http://[::1]:80".to_string())
        );
    }

    #[test]
    fn get_sends_the_bearer_token_and_reads_a_sized_body() {
        let (tx, rx) = mpsc::channel();
        let url = serve(move |req, mut s| {
            tx.send((req.line, req.headers)).unwrap();
            s.write_all(sized(503, "application/json", "{\"status\":\"draining\"}").as_bytes()).unwrap();
        });
        let ep = Endpoint::parse(&format!("{url}/base"), Some("sekrit".into())).unwrap();
        let r = ep.get("/healthz", T).unwrap();
        assert_eq!((r.status, r.text().as_str(), r.header("content-type")), (503, "{\"status\":\"draining\"}", Some("application/json")));
        let (line, headers) = rx.recv().unwrap();
        assert_eq!(line, "GET /base/healthz HTTP/1.1");
        assert!(headers.contains(&("authorization".into(), "Bearer sekrit".into())), "{headers:?}");
    }

    #[test]
    fn post_carries_the_body_and_reads_until_close() {
        let url = serve(|req, mut s| {
            let answer = format!("HTTP/1.1 200 OK\r\n\r\nyou sent {} as {}", req.body, req.headers.iter().find(|(k, _)| k == "content-type").unwrap().1);
            s.write_all(answer.as_bytes()).unwrap();
        });
        let r = Endpoint::parse(&url, None).unwrap().post("/v1/chat/completions", "{\"a\":1}", T).unwrap();
        assert_eq!(r.text(), "you sent {\"a\":1} as application/json");
    }

    /// What there is of an answer whose server died in the middle of it is not the answer.
    #[test]
    fn a_body_that_ends_before_its_length_is_an_error() {
        let url = serve(|req, mut s| {
            let whole = sized(if req.line.contains("/busy") { 429 } else { 200 }, "text/plain", "sparkplug_x 12345");
            s.write_all(&whole.as_bytes()[..whole.len() - 3]).unwrap();
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        assert_eq!(ep.get("/metrics", T), Err(HttpError::Io("the body ended 3 bytes before its Content-Length".into())));
        // Of one that says what went wrong, a part is better than nothing.
        let e = ep.post_sse("/busy", "{}", T, &mut |_, _| true).unwrap_err();
        assert_eq!(e, HttpError::Status { status: 429, body: "sparkplug_x 12".into() });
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
        let mut seen = vec![];
        let t0 = Instant::now();
        let end = Endpoint::parse(&url, None).unwrap().post_sse("/v1/chat/completions", "{}", T, &mut |data, at| {
            assert!(at >= t0);
            seen.push(data.to_string());
            true
        });
        assert_eq!(end, Ok(SseEnd::Done));
        assert_eq!(seen, ["{\"a\":1}", "two\nlines", "three"]);
    }

    #[test]
    fn a_stream_without_done_is_reported_closed_and_a_hang_up_closes_the_socket() {
        let (tx, rx) = mpsc::channel();
        let url = serve(move |req, mut s| {
            if req.body.contains("forever") {
                // Writes until the client goes away.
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
        assert_eq!(
            ep.post_sse("/x", "{}", T, &mut |_, _| {
                n += 1;
                true
            }),
            Ok(SseEnd::Closed)
        );
        assert_eq!(n, 1);
        let mut ticks = 0;
        let end = ep.post_sse("/x", "{\"forever\":true}", T, &mut |_, _| {
            ticks += 1;
            ticks < 3
        });
        assert_eq!((end, ticks), (Ok(SseEnd::HungUp), 3));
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
                let r = Endpoint::parse(&url, None).unwrap().post_sse("/x", what, Duration::from_millis(400), &mut |_, _| {
                    n += 1;
                    true
                });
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
                // Until the client has given up and left.
                let _ = s.read(&mut [0]);
                sized(200, "text/plain", "late")
            } else if req.line.contains("/garbage") {
                "SMTP ready\r\n\r\n".to_string()
            } else {
                sized(429, "application/json", "{\"error\":{\"code\":\"queue_full\"}}")
            };
            let _ = s.write_all(answer.as_bytes());
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        let e = ep.post_sse("/v1/chat/completions", "{}", T, &mut |_, _| true).unwrap_err();
        assert_eq!(e, HttpError::Status { status: 429, body: "{\"error\":{\"code\":\"queue_full\"}}".into() });
        assert!(e.to_string().starts_with("HTTP 429: "));
        assert!(matches!(ep.get("/garbage", T), Err(HttpError::Protocol(_))));
        assert_eq!(ep.get("/slow", Duration::from_millis(100)), Err(HttpError::Io("timed out waiting for the server".into())));
        let nobody = Endpoint { port: 1, ..ep };
        assert!(matches!(nobody.get("/healthz", T), Err(HttpError::Connect(_))));
    }
}

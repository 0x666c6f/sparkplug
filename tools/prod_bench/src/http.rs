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

fn timed_out(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

fn io_err(e: io::Error) -> HttpError {
    match e.kind() {
        _ if timed_out(&e) => HttpError::Io("timed out waiting for the server".into()),
        io::ErrorKind::InvalidData => HttpError::Protocol(e.to_string()),
        _ => HttpError::Io(e.to_string()),
    }
}

/// A number written in digits and nothing else: `parse` would take a sign too.
fn digits(s: &str, radix: u32) -> Option<u64> {
    if s.chars().all(|c| c.is_digit(radix)) {
        u64::from_str_radix(s, radix).ok()
    } else {
        None
    }
}

impl Endpoint {
    /// `http://HOST[:PORT][/PREFIX]`, or `HOST:PORT`, an IPv6 address in brackets. Reports and errors show the URL, and every
    /// request puts its path behind it, so it may hold neither a password nor a query. An error never shows a secret.
    pub fn parse(url: &str, api_key: Option<String>) -> Result<Endpoint, String> {
        if url.contains('@') {
            return Err("the URL holds an '@', as one with a user or a password does: a key goes in --api-key (and an '@' of a path is %40)".into());
        }
        if api_key.as_ref().is_some_and(|k| k.chars().any(char::is_control)) {
            return Err("the API key holds a line break or another control character, which no header may".into());
        }
        if let Some(c) = url.chars().find(|c| !c.is_ascii_graphic() || matches!(c, '?' | '#')) {
            return Err(format!("{url:?}: {c:?} has no place in the URL of a server"));
        }
        let (scheme, rest) = url.split_once("://").unwrap_or(("http", url));
        if !scheme.eq_ignore_ascii_case("http") {
            return Err(format!("{url}: only http:// is spoken here, not {scheme}:// (use an SSH tunnel or a local proxy)"));
        }
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        let (host, port) = match authority.strip_prefix('[') {
            // An IPv6 literal.
            Some(v6) => match v6.split_once(']') {
                Some((h, "")) => (h, None),
                Some((h, tail)) => (h, Some(tail.strip_prefix(':').unwrap_or("no ':'"))),
                None => return Err(format!("{url}: unclosed '['")),
            },
            None => match authority.rsplit_once(':') {
                Some((h, _)) if h.contains(':') => return Err(format!("{url}: an IPv6 address goes in brackets, as in http://[::1]:8000")),
                Some((h, p)) => (h, Some(p)),
                None => (authority, None),
            },
        };
        let port = match port {
            Some(p) => digits(p, 10).and_then(|n| u16::try_from(n).ok()).filter(|n| *n > 0).ok_or_else(|| format!("{url}: {p:?} is not a port"))?,
            None => 80,
        };
        if host.is_empty() {
            return Err(format!("{url}: no host"));
        }
        let path = path.trim_end_matches('/');
        let path = match path.strip_suffix("v1") {
            Some(p) if p.is_empty() || p.ends_with('/') => p.trim_end_matches('/'),
            _ => path,
        };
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

/// The most taken of an answer's head, interim answers included, and of what stands around one chunk of its body.
const MAX_HEAD: u64 = 256 << 10;

/// Reads one line into `line`, its end left off; `false` where the stream ends first, `line` then being what came of it.
fn read_line(r: &mut io::Take<impl BufRead>, line: &mut String) -> io::Result<bool> {
    let mut bytes = vec![];
    r.read_until(b'\n', &mut bytes)?;
    let whole = bytes.last() == Some(&b'\n');
    if !whole && r.limit() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("a head of more than {} KiB", MAX_HEAD >> 10)));
    }
    *line = String::from_utf8_lossy(&bytes).trim_end_matches(['\r', '\n']).to_string();
    Ok(whole)
}

/// One status line and the headers behind it.
fn read_head(r: &mut io::Take<impl BufRead>) -> Result<(u16, Vec<(String, String)>), HttpError> {
    let mut line = String::new();
    if !read_line(r, &mut line).map_err(io_err)? && line.is_empty() {
        return Err(HttpError::Protocol("the server closed the connection without answering".into()));
    }
    let status = line
        .strip_prefix("HTTP/1.")
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .filter(|s| (100..=999).contains(s))
        .ok_or_else(|| HttpError::Protocol(format!("status line {:?}", line.chars().take(160).collect::<String>())))?;
    let mut headers = vec![];
    loop {
        if !read_line(r, &mut line).map_err(io_err)? {
            return Err(HttpError::Protocol("the connection closed inside the headers".into()));
        }
        if line.is_empty() {
            return Ok((status, headers));
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
}

enum BodyKind {
    Chunked,
    Sized,
    UntilClose,
}

/// Where the body of an answer ends (RFC 9112, section 6.3), and the length of a sized one. What cannot be told from the head
/// is an error: a body read up to a guess would pass for the whole one.
fn framing(status: u16, headers: &[(String, String)]) -> Result<(BodyKind, u64), HttpError> {
    if status < 200 || matches!(status, 204 | 304) {
        return Ok((BodyKind::Sized, 0));
    }
    // Either header may come more than once, or as a list.
    let values = |name: &str| -> Vec<String> {
        headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name)).flat_map(|(_, v)| v.split(',')).map(|v| v.trim().to_ascii_lowercase()).collect()
    };
    let (mut codings, lengths) = (values("transfer-encoding"), values("content-length"));
    codings.retain(|c| !matches!(c.as_str(), "" | "identity"));
    match (codings.as_slice(), lengths.as_slice()) {
        ([], []) => Ok((BodyKind::UntilClose, 0)),
        ([], [first, rest @ ..]) => match digits(first, 10) {
            Some(n) if rest.iter().all(|l| l == first) => Ok((BodyKind::Sized, n)),
            _ => Err(HttpError::Protocol(format!("Content-Length {:?}", lengths.join(", ")))),
        },
        ([coding], _) if coding == "chunked" => Ok((BodyKind::Chunked, 0)),
        _ => Err(HttpError::Protocol(format!("Transfer-Encoding {:?}", codings.join(", ")))),
    }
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

impl<R: BufRead> Body<R> {
    /// Reads up to the data of the next chunk and returns its size. 0 is the end of the body, its trailers read as well.
    fn next_chunk(&mut self) -> io::Result<u64> {
        let (mut r, mut line) = (self.r.by_ref().take(MAX_HEAD), String::new());
        if self.started {
            // Only a line end may follow the data of the chunk before. If the stream ends here, there is no size below either.
            read_line(&mut r, &mut line)?;
            if !line.is_empty() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "a chunk with more data than its size"));
            }
        }
        self.started = true;
        if !read_line(&mut r, &mut line)? {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ended inside a chunked body"));
        }
        // Extensions may follow the size.
        let size = line.split(';').next().unwrap_or_default().trim();
        let n = digits(size, 16).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size {size:?}")))?;
        if n == 0 {
            // Trailers, up to the blank line. The body is whole without them.
            while read_line(&mut r, &mut line)? && !line.is_empty() {}
        }
        Ok(n)
    }
}

impl<R: BufRead> Read for Body<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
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
                    self.left = self.next_chunk()?;
                    if self.left == 0 {
                        self.done = true;
                        return Ok(0);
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

/// The lines of an event stream, which end in CRLF, LF or CR.
struct Lines<R> {
    r: R,
    /// The last line ended in CR. An LF right behind it belongs to it: the line is handed out without waiting to see one.
    after_cr: bool,
}

impl<R: BufRead> Lines<R> {
    /// Appends the next line to `line`, its end left off; `false` as in [`read_line`].
    fn read(&mut self, line: &mut Vec<u8>) -> io::Result<bool> {
        loop {
            let buf = match self.r.fill_buf() {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if buf.is_empty() {
                return Ok(false);
            }
            let skip = usize::from(std::mem::take(&mut self.after_cr) && buf[0] == b'\n');
            let end = buf[skip..].iter().position(|b| matches!(b, b'\r' | b'\n')).map(|at| skip + at);
            line.extend_from_slice(&buf[skip..end.unwrap_or(buf.len())]);
            self.after_cr = end.is_some_and(|at| buf[at] == b'\r');
            let used = end.map_or(buf.len(), |at| at + 1);
            self.r.consume(used);
            if end.is_some() {
                return Ok(true);
            }
        }
    }
}

/// Reads server-sent events: `on_event` gets the data of each, until it returns `false`, `[DONE]` or the end of the stream,
/// which an event left without its blank line does not outlive. `[DONE]` needs none: all was said when its line is there.
fn read_events(r: impl BufRead, on_event: &mut dyn FnMut(&str) -> bool) -> io::Result<SseEnd> {
    let mut lines = Lines { r, after_cr: false };
    let (mut data, mut line, mut pending) = (String::new(), vec![], false);
    loop {
        line.clear();
        let whole = lines.read(&mut line)?;
        let text = String::from_utf8_lossy(&line);
        if text.is_empty() && whole {
            if pending && !on_event(&data) {
                return Ok(SseEnd::HungUp);
            }
            data.clear();
            pending = false;
        }
        // A comment (`: keep-alive`) is a line without a field, and `event:`, `id:` and `retry:` carry nothing here. The first
        // field of a stream may have a byte order mark before it.
        let (field, value) = text.split_once(':').unwrap_or((&text, ""));
        if field.trim_start_matches('\u{feff}') == "data" {
            if pending {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            pending = true;
            if data.trim() == "[DONE]" {
                return Ok(SseEnd::Done);
            }
        }
        if !whole {
            return Ok(SseEnd::Closed);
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
    fn send(&mut self, method: &str, path: &str, body: Option<&str>, accept: &str) -> io::Result<Instant> {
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
        self.stream.write_all(&bytes)?;
        self.stream.flush()?;
        Ok(Instant::now())
    }

    /// Writes one request and reads the head of its answer; returns when the last byte of the request went to the socket too.
    fn exchange(&mut self, method: &str, path: &str, body: Option<&str>, accept: &str, any_byte: bool) -> Result<(Instant, Answer), HttpError> {
        match self.send(method, path, body, accept) {
            Ok(sent) => Ok((sent, self.answer(any_byte)?)),
            Err(e) if timed_out(&e) => Err(io_err(e)),
            // A server may refuse a request by its head and close while the body is still being written. The refusal is the
            // answer then, and the broken connection only how it ended.
            Err(e) => match self.answer(any_byte) {
                Ok(a) if a.status != 200 => Ok((Instant::now(), a)),
                _ => Err(io_err(e)),
            },
        }
    }

    /// Reads the status line and the headers. The silence starts here, the request being sent;
    /// `any_byte` as in [`Timed`].
    fn answer(&self, any_byte: bool) -> Result<Answer, HttpError> {
        let silence = Rc::new(Silence { limit: self.timeout, since: Cell::new(Instant::now()) });
        let stream = self.stream.try_clone().map_err(io_err)?;
        let mut r = BufReader::new(Timed { stream, silence: silence.clone(), any_byte });
        let mut head = r.by_ref().take(MAX_HEAD);
        let (status, headers) = loop {
            let (status, headers) = read_head(&mut head)?;
            // 100 Continue or 103 Early Hints: the answer is still to come. Behind 101 none would.
            if status >= 200 || status == 101 {
                break (status, headers);
            }
        };
        let (kind, left) = framing(status, &headers)?;
        silence.broken();
        Ok(Answer { status, headers, body: Body { r, kind, left, started: false, done: false }, silence })
    }

    /// One request, its whole answer read. A refusal counts with as much of its body as came.
    pub fn request(mut self, method: &str, path: &str, body: Option<&str>) -> Result<Response, HttpError> {
        let (_, mut a) = self.exchange(method, path, body, "application/json, text/plain", true)?;
        let mut bytes = vec![];
        match a.body.read_to_end(&mut bytes) {
            Err(e) if a.status == 200 => Err(io_err(e)),
            _ => Ok(Response { status: a.status, headers: a.headers, body: bytes }),
        }
    }

    /// POSTs `body` and reads the answer as server-sent events: `on_event(data, arrival)` for the
    /// payload of each `data:` event, in order, until `[DONE]`, the end of the stream, or until it
    /// returns `false` (the client then hangs up). An event's arrival is the moment the blank line
    /// that completes it was read. Any status but 200 is an error carrying the body, and so is a
    /// stream without an event for the connection's timeout, whatever comments it carries.
    pub fn post_sse(mut self, path: &str, body: &str, on_event: &mut dyn FnMut(&str, Instant) -> bool) -> Result<SseOutcome, HttpError> {
        let (sent, mut a) = self.exchange("POST", path, Some(body), "text/event-stream", false)?;
        if a.status != 200 {
            let mut bytes = vec![];
            let _ = a.body.read_to_end(&mut bytes);
            return Err(HttpError::Status { status: a.status, body: String::from_utf8_lossy(&bytes).into_owned() });
        }
        let silence = a.silence;
        let end = read_events(BufReader::new(a.body), &mut |data| {
            let at = Instant::now();
            silence.broken();
            on_event(data, at)
        })
        .map_err(|e| match io_err(e) {
            HttpError::Io(m) if silence.since.get().elapsed() >= silence.limit => {
                HttpError::Io(format!("{m}: no event for {} s, keep-alive comments aside", silence.limit.as_secs_f64()))
            }
            other => other,
        })?;
        if end == SseEnd::HungUp {
            let _ = self.stream.shutdown(Shutdown::Both);
        }
        Ok(SseOutcome { end, sent })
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

    /// GETs from a server that writes `wire` and closes.
    fn get(wire: &str) -> Result<Response, HttpError> {
        let wire = wire.to_string();
        let url = serve(move |_, mut s| s.write_all(wire.as_bytes()).unwrap());
        Endpoint::parse(&url, None).unwrap().get("/x", T)
    }

    /// The events a server's `stream` holds and how the client says it ended.
    fn events(stream: &[u8]) -> (Result<SseEnd, HttpError>, Vec<String>) {
        let stream = stream.to_vec();
        let url = serve(move |_, mut s| {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").unwrap();
            s.write_all(&stream).unwrap();
        });
        let mut seen = vec![];
        let out = Endpoint::parse(&url, None).unwrap().connect(T).unwrap().post_sse("/x", "{}", &mut |data, _| {
            seen.push(data.to_string());
            true
        });
        (out.map(|o| o.end), seen)
    }

    #[test]
    fn a_url_that_would_be_misread_is_refused() {
        let refused = |url: &str| Endpoint::parse(url, None).expect_err(url);
        for url in ["http://::1", "http://fe80::1", "http://2001:db8::1:8000", "::1"] {
            assert!(refused(url).contains("in brackets"), "{}", refused(url));
        }
        for port in ["0", "+80", "-1", "65536", "8e1", ""] {
            assert!(refused(&format!("http://h:{port}")).contains("not a port"), "{}", refused(&format!("http://h:{port}")));
        }
        for url in ["http://[::1]8000", "http://[::1]:", "http://[]:80", "http://", "", "/v1"] {
            refused(url);
        }
        for url in
            ["http://h:1/v1?key=1", "http://h:1/#top", "http://h?x", "http://h:1/a b", "http://h:1/\r\nX-Evil: 1", " http://h:1", "http://h:1\n", "http://hé:1"]
        {
            assert!(refused(url).contains("has no place in the URL"), "{}", refused(url));
        }
        assert_eq!(Endpoint::parse("HTTP://h:1", None).unwrap().url(), "http://h:1", "a scheme has no case");
    }

    #[test]
    fn only_a_whole_v1_segment_is_dropped_from_the_prefix() {
        let base = |path: &str| Endpoint::parse(&format!("http://h:1{path}"), None).unwrap().base;
        assert_eq!(["/v1", "/v1//", "/api/v1", "/api/v1/"].map(base), ["", "", "/api", "/api"]);
        assert_eq!(["/myv1", "/api/xv1/", "/v1beta", "/v1/x"].map(base), ["/myv1", "/api/xv1", "/v1beta", "/v1/x"]);
    }

    #[test]
    fn a_secret_is_refused_where_it_would_be_shown_and_not_shown_there() {
        for url in ["http://me:sekrit@h:1/v1", "me:sekrit@h:1", "https://me:sekrit@h:1", "http://sekrit@h", "http://me:se/sekrit@h:1"] {
            let e = Endpoint::parse(url, None).expect_err(url);
            assert!(!e.contains("sekrit"), "{e}");
        }
        for key in ["sekrit\n", "sekrit\r\nX-Evil: 1", "\0sekrit"] {
            let e = Endpoint::parse("http://h:1", Some(key.into())).expect_err(key);
            assert!(e.contains("key") && !e.contains("sekrit"), "{e}");
        }
    }

    #[test]
    fn an_interim_answer_is_not_the_answer() {
        let interim = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\nLink: </x>; rel=preload\r\nContent-Length: 9\r\n\r\n";
        let r = get(&format!("{interim}{}", sized(200, "text/plain", "ok"))).unwrap();
        assert_eq!((r.status, r.text().as_str(), r.header("Link"), r.header("CONTENT-LENGTH")), (200, "ok", None, Some("2")));
        assert!(matches!(get(interim), Err(HttpError::Protocol(_))), "nothing else came");
        let url =
            serve(move |_, mut s| s.write_all(format!("{interim}{}", chunked("text/event-stream", &["data: a\n\ndata: [DONE]\n\n"])).as_bytes()).unwrap());
        let out = Endpoint::parse(&url, None).unwrap().connect(T).unwrap().post_sse("/x", "{}", &mut |_, _| true).unwrap();
        assert_eq!(out.end, SseEnd::Done);
    }

    #[test]
    fn an_answer_without_a_body_ends_with_its_head() {
        // The connection stays open for a while, and a client that waits for a body waits as long.
        let url = serve(|req, mut s| {
            let status = req.line.split(['/', ' ']).nth(2).unwrap().to_string();
            s.write_all(format!("HTTP/1.1 {status} X\r\nContent-Length: 5\r\n\r\n").as_bytes()).unwrap();
            std::thread::sleep(T);
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        for status in [204, 304] {
            let t0 = Instant::now();
            let r = ep.get(&format!("/{status}"), 2 * T).unwrap();
            assert_eq!((r.status, r.body.len()), (status, 0));
            assert!(t0.elapsed() < T, "{status}: it waited {:?}", t0.elapsed());
        }
    }

    #[test]
    fn a_body_ends_where_its_head_says_or_the_head_is_refused() {
        let head = |headers: &str, body: &str| get(&format!("HTTP/1.1 200 OK\r\n{headers}\r\n{body}")).map(|r| r.text());
        let ok = |s: &str| Ok(s.to_string());
        assert_eq!(head("content-LENGTH:5\r\n", "helloEXTRA"), ok("hello"));
        assert_eq!(head("Content-Length: 5\r\nContent-Length: 5\r\n", "helloEXTRA"), ok("hello"), "said twice, and the same");
        assert_eq!(head("Content-Length: 5, 5\r\n", "helloEXTRA"), ok("hello"));
        assert_eq!(head("Content-Length: 0\r\n", "EXTRA"), ok(""));
        assert_eq!(head("tRANSFER-eNCODING: ChunKed\r\nContent-Length: 3\r\n", "5\r\nhello\r\n0\r\n\r\n"), ok("hello"), "the chunks count, not the length");
        assert_eq!(head("Transfer-Encoding: identity\r\nContent-Length: 5\r\n", "helloEXTRA"), ok("hello"));
        assert_eq!(head("Transfer-Encoding: identity\r\nTransfer-Encoding: chunked\r\n", "5\r\nhello\r\n0\r\n\r\n"), ok("hello"), "in a second header");
        for refused in [
            "Content-Length: five\r\n",
            "Content-Length: -5\r\n",
            "Content-Length: +5\r\n",
            "Content-Length: 5 5\r\n",
            "Content-Length: \r\n",
            "Content-Length: 99999999999999999999\r\n",
            "Content-Length: 5\r\nContent-Length: 6\r\n",
            "Content-Length: 5, 6\r\n",
            "Transfer-Encoding: gzip\r\n",
            "Transfer-Encoding: gzip, chunked\r\n",
            "Transfer-Encoding: xchunked\r\n",
        ] {
            assert!(matches!(head(refused, "hello"), Err(HttpError::Protocol(_))), "{refused:?}: {:?}", head(refused, "hello"));
        }
    }

    #[test]
    fn a_head_is_read_whatever_bytes_it_holds_but_not_for_ever() {
        let url = serve(|req, mut s| {
            if req.line.contains("/latin1") {
                s.write_all(b"HTTP/1.1 200 D\xe9j\xe0 vu\r\nX-Name: \xe9\r\nContent-Length: 2\r\n\r\nok").unwrap();
            } else {
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\n");
                while s.write_all(b"X-Padding: and so on, and so on, and so on, and so on, and so on, and so on\r\n").is_ok() {}
            }
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        assert_eq!(ep.get("/latin1", T).map(|r| r.text()), Ok("ok".into()));
        assert!(matches!(ep.get("/endless", T), Err(HttpError::Protocol(m)) if m == "a head of more than 256 KiB"));
    }

    #[test]
    fn a_chunked_body_is_read_whole_or_refused() {
        let body = |wire: &str| get(&format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{wire}")).map(|r| r.text());
        let ok = |s: &str| Ok(s.to_string());
        assert_eq!(body("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), ok("hello world"));
        assert_eq!(
            body("5;name=\"a\"\r\nhello\r\n000B ; x\r\n\r\nand\nlines\r\n0;last\r\nTrailer: 1\r\nAnother: 2\r\n\r\n"),
            ok("hello\r\nand\nlines"),
            "extensions, trailers"
        );
        assert_eq!(body("5\nhello\n0\n\n"), ok("hello"), "lines may end in LF alone");
        assert_eq!(body("5\r\nhello\r\n0\r\n"), ok("hello"), "the last chunk is there, only the blank line behind it is not");
        assert_eq!(body("0\r\n\r\n"), ok(""));
        for (cut, wire) in [
            ("before the first chunk", ""),
            ("inside a size", "5\r\nhello\r\n1"),
            ("inside a size that starts with 0", "5\r\nhello\r\n0"),
            ("before the data", "5\r\n"),
            ("inside the data", "5\r\nhel"),
            ("before the line end of a chunk", "5\r\nhello"),
            ("before the last chunk", "5\r\nhello\r\n"),
        ] {
            assert!(matches!(body(wire), Err(HttpError::Io(m)) if m.contains("ended")), "cut {cut}: {:?}", body(wire));
        }
        for (what, wire) in [
            ("no size", "\r\nhello\r\n0\r\n\r\n"),
            ("not a size", "xyz\r\nhello\r\n0\r\n\r\n"),
            ("a negative size", "-5\r\nhello\r\n0\r\n\r\n"),
            ("a size with a sign", "+5\r\nhello\r\n0\r\n\r\n"),
            ("a size past 64 bits", "10000000000000005\r\nhello\r\n0\r\n\r\n"),
            ("more data than its size", "5\r\nhello, world\r\n0\r\n\r\n"),
            ("no line end behind the data", "5\r\nhello0\r\n\r\n"),
        ] {
            assert!(matches!(body(wire), Err(HttpError::Protocol(_))), "{what}: {:?}", body(wire));
        }
    }

    #[test]
    fn an_event_stream_is_framed_as_its_standard_says() {
        let all = |events: &[&str]| (Ok(SseEnd::Done), events.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        for end in ["\n", "\r\n", "\r"] {
            let stream = ": hi\ndata: one\n\ndata:two\n\ndata:  three\n\n\n\nid: 7\nevent: x\ndata: four\ndata\ndata: more\nretry: 5\n\ndata: [DONE]\n\n";
            let lines = stream.replace('\n', end);
            assert_eq!(events(lines.as_bytes()), all(&["one", "two", " three", "four\n\nmore"]), "lines that end in {end:?}");
        }
        assert_eq!(events(b"\xef\xbb\xbfdata: one\n\ndata: [DONE]\n\n"), all(&["one"]), "a byte order mark opens the stream");
        assert_eq!(events(b"data: caf\xe9\n\ndata: [DONE]\n\n"), all(&["caf\u{fffd}"]), "a byte that is not UTF-8 costs its character, not the stream");
        assert_eq!(events(b"database: x\ndatum\n data: y\n\ndata: [DONE]\n\n"), all(&[]), "other fields");
    }

    #[test]
    fn neither_events_nor_chunks_depend_on_the_pieces_their_bytes_come_in() {
        for end in ["\n", "\r\n", "\r"] {
            let stream = "data: one\n\n: hi\n\nevent: x\ndata: two\ndata: lines\n\ndata: é\n\ndata: [DONE]\n\n".replace('\n', end);
            for size in 1..=stream.len() {
                let mut seen = vec![];
                let ended = read_events(BufReader::with_capacity(size, stream.as_bytes()), &mut |data| {
                    seen.push(data.to_string());
                    true
                });
                assert_eq!((ended.unwrap(), seen), (SseEnd::Done, vec!["one".into(), "two\nlines".into(), "é".into()]), "{size} bytes at a time, {end:?}");
            }
        }
        let wire = b"5;x=1\r\nhello\r\n0C\r\n, \r\nworld\r\n!\r\n0\r\nTrailer: 1\r\n\r\nmore";
        for size in 1..=wire.len() {
            let mut body = Body { r: BufReader::with_capacity(size, wire.as_slice()), kind: BodyKind::Chunked, left: 0, started: false, done: false };
            let (mut out, mut piece) = (vec![], [0; 3]);
            assert_eq!(body.read(&mut []).unwrap(), 0, "an empty buffer takes nothing, and is no end");
            loop {
                match body.read(&mut piece).unwrap() {
                    0 => break,
                    n => out.extend_from_slice(&piece[..n]),
                }
            }
            assert_eq!((String::from_utf8(out).unwrap().as_str(), body.read(&mut piece).unwrap()), ("hello, \r\nworld\r\n!", 0), "{size} bytes at a time");
        }
    }

    #[test]
    fn done_counts_as_soon_as_it_is_there() {
        let all = |end: SseEnd| (Ok(end), vec!["one".to_string()]);
        for last in ["data: [DONE]\n", "data: [DONE]", "data:[DONE]\r", "data: [DONE] \n\n"] {
            assert_eq!(events(format!("data: one\n\n{last}").as_bytes()), all(SseEnd::Done), "{last:?} at the end of the stream");
        }
        // An event that the stream ends in is not one: what is missing of it is not known.
        for cut in ["data: two\n", "data: two", "data: [DON", ": [DONE]\n\n"] {
            assert_eq!(events(format!("data: one\n\n{cut}").as_bytes()), all(SseEnd::Closed), "{cut:?}");
        }
        let url = serve(|_, mut s| {
            s.write_all(b"HTTP/1.1 200 OK\r\n\r\ndata: one\n\ndata: [DONE]\n").unwrap();
            std::thread::sleep(T);
        });
        let conn = Endpoint::parse(&url, None).unwrap().connect(Duration::from_secs(2)).unwrap();
        assert_eq!(conn.post_sse("/x", "{}", &mut |_, _| true).map(|o| o.end), Ok(SseEnd::Done), "the server need not close either");
    }

    #[test]
    fn a_refusal_is_kept_whatever_its_body_is_like() {
        let url = serve(|req, mut s| {
            let head = if req.line.contains("/cut") { "Content-Length: 50\r\n" } else { "" };
            s.write_all(format!("HTTP/1.1 503 X\r\n{head}\r\n").as_bytes()).unwrap();
            s.write_all(b"d\xe9bord\xe9").unwrap();
        });
        let ep = Endpoint::parse(&url, None).unwrap();
        for path in ["/latin1", "/cut"] {
            let refused = HttpError::Status { status: 503, body: "d\u{fffd}bord\u{fffd}".into() };
            assert_eq!(ep.connect(T).unwrap().post_sse(path, "{}", &mut |_, _| true).unwrap_err(), refused, "{path}");
            assert_eq!(ep.get(path, T).map(|r| (r.status, r.text())), Ok((503, "d\u{fffd}bord\u{fffd}".into())), "{path}");
        }
    }

    #[test]
    fn a_refusal_sent_before_the_whole_request_was_read_is_not_a_broken_pipe() {
        // Reads the head, answers and closes with the body unread: the client is still writing then.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let ep = Endpoint::parse(&format!("http://{}", l.local_addr().unwrap()), None).unwrap();
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let mut head = [0; 512];
                let n = s.read(&mut head).unwrap_or(0);
                if !head[..n].starts_with(b"POST /mute") {
                    let _ = s.write_all(sized(413, "text/plain", "too long").as_bytes());
                }
            }
        });
        let body = "x".repeat(64 << 20);
        let refused = HttpError::Status { status: 413, body: "too long".into() };
        assert_eq!(ep.connect(T).unwrap().post_sse("/x", &body, &mut |_, _| true).unwrap_err(), refused);
        assert_eq!(ep.post_json("/x", &body, T).map(|r| (r.status, r.text())), Ok((413, "too long".into())));
        assert!(matches!(ep.post_json("/mute", &body, T), Err(HttpError::Io(_))), "no answer: the error is that of the write");
    }
}

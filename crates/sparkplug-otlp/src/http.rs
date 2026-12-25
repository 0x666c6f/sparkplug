//! One request to the collector, and what its answer means for the spans in it (the OTLP
//! specification's "OTLP/HTTP Response").
//!
//! HTTP/1.1 with a connection per request: there is at most one a second, mostly to a collector on
//! the same machine, and a connection that was kept might be gone when it is needed. Everything ends
//! at a deadline, however slowly the other side reads or writes; only the lookup of a name takes as
//! long as the system lets it.
use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::endpoint::GRPC_PORT;
use crate::{from_now, Endpoint, Headers};

/// The most that is read of an answer: what the specification recommends. A collector's is a few bytes.
const MAX_ANSWER: usize = 4 << 20;
/// The longest that a single read or write waits: how soon an attempt sees that it is to end.
const WAIT: Duration = Duration::from_millis(100);
/// How long the pieces of an answer gather before the next read. The collector decides how many it sends,
/// and each read costs the machine that serves two system calls.
const GATHER: Duration = Duration::from_millis(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The collector has the spans, except `rejected` of them, which it will not take. `note` is what
    /// it has to say about them, if anything.
    Taken { rejected: u64, note: Option<String> },
    /// It asks to come back, and may say when: the same request may be sent again.
    Later { why: String, after: Option<Duration> },
    /// There is no answer: the same request may be sent again.
    Away { why: String },
    /// The collector will not take this request, however often it is sent.
    Refused { status: u16, why: String },
}

/// Sends `body` and returns what became of it, within `limit`. The exporter may be told to stop in the
/// middle of an attempt, so once there is a connection `stop` is asked at every wait for an end before
/// that.
pub(crate) fn post(to: &Endpoint, headers: &Headers, body: &str, limit: Duration, stop: &dyn Fn() -> Option<Instant>) -> Answer {
    let begun = Instant::now();
    let mut reply = Reply::default();
    let r = exchange(to, headers, body, &Deadline { at: from_now(limit), stop }, &mut reply);
    if reply.has_head() {
        return reply.meaning(headers);
    }
    let mut why = match r {
        _ if reply.next == Next::Nonsense => "what answers there does not speak HTTP/1.1".into(),
        Err(e) if has_waited(&e) => format!("no answer within {:.1} s", begun.elapsed().min(limit).as_secs_f64()),
        Err(e) => e.to_string(),
        Ok(()) if reply.is_enough() => "the head of the answer has no end".into(),
        Ok(()) => "the connection ended without an answer".into(),
    };
    if to.port == GRPC_PORT {
        why += "; port 4317 is mostly OTLP over gRPC, and this exporter speaks HTTP, whose port is 4318";
    }
    Answer::Away { why }
}

/// When an attempt has to be over.
struct Deadline<'a> {
    at: Instant,
    stop: &'a dyn Fn() -> Option<Instant>,
}

impl Deadline<'_> {
    /// The time that is left, which no wait may pass. An error once there is none.
    fn left(&self) -> io::Result<Duration> {
        let at = (self.stop)().map_or(self.at, |stop| stop.min(self.at));
        let left = at.saturating_duration_since(Instant::now());
        if left < Duration::from_millis(1) {
            return Err(ErrorKind::TimedOut.into());
        }
        Ok(left)
    }
}

fn exchange(to: &Endpoint, headers: &Headers, body: &str, deadline: &Deadline, reply: &mut Reply) -> io::Result<()> {
    deadline.left()?;
    let addresses: Vec<SocketAddr> = (to.host.as_str(), to.port).to_socket_addrs()?.collect();
    let mut s = connect(&addresses, deadline)?;
    s.set_nodelay(true)?;
    let head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: sparkplug-otlp/{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n",
        to.path,
        to.host_field(),
        env!("CARGO_PKG_VERSION"),
        body.len(),
        headers.lines()
    );
    let sent = send(&mut s, head.as_bytes(), deadline, reply).and_then(|()| send(&mut s, body.as_bytes(), deadline, reply));
    // A collector that refuses a request may answer before it has read all of it, and close: what
    // it said counts more than the write that failed.
    let received = receive(&mut s, deadline, reply);
    if sent.is_err() && reply.is_success() && reply.next != Next::End {
        // It began to say yes before it had the whole request, which it never got.
        *reply = Reply::default();
    }
    sent.and(received)
}

/// A connection to the first address that takes one. An address that does not answer uses up its
/// share of the time and leaves the others theirs: a name may have one that nothing reaches.
fn connect(addresses: &[SocketAddr], deadline: &Deadline) -> io::Result<TcpStream> {
    let mut last = io::Error::new(ErrorKind::NotFound, "the host has no address");
    for (i, address) in addresses.iter().enumerate() {
        let share = deadline.left()? / (addresses.len() - i) as u32;
        match TcpStream::connect_timeout(address, share) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Sends `bytes`, unless the collector stops reading and says no: then it does not want the rest. One that
/// says yes may still be reading.
fn send(s: &mut TcpStream, mut bytes: &[u8], deadline: &Deadline, reply: &mut Reply) -> io::Result<()> {
    while !bytes.is_empty() {
        s.set_write_timeout(Some(deadline.left()?.min(WAIT)))?;
        match s.write(bytes) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if has_waited(&e) => {
                read(s, Duration::from_millis(1), reply)?;
                if !reply.is_success() && (reply.has_head() || reply.is_enough()) {
                    return Ok(());
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn receive(s: &mut TcpStream, deadline: &Deadline, reply: &mut Reply) -> io::Result<()> {
    while !reply.is_enough() && read(s, deadline.left()?.min(WAIT), reply)? {
        thread::sleep(GATHER);
    }
    Ok(())
}

/// Takes in what arrives within `wait`, if anything does. `false` at the end of the connection.
fn read(s: &mut TcpStream, wait: Duration, reply: &mut Reply) -> io::Result<bool> {
    let mut buf = [0u8; 16 << 10];
    s.set_read_timeout(Some(wait))?;
    match s.read(&mut buf) {
        Ok(n) => {
            reply.take(&buf[..n]);
            Ok(n > 0)
        }
        Err(e) if e.kind() == ErrorKind::Interrupted || has_waited(&e) => Ok(true),
        Err(e) => Err(e),
    }
}

/// Whether a wait came to its end. Systems have two names for that.
fn has_waited(e: &io::Error) -> bool {
    matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
}

/// An answer as far as it has arrived. What has been read of it is not read again: it costs no more than
/// its length, however small the pieces are that it comes in.
#[derive(Debug, Default)]
struct Reply {
    /// How much has arrived, interim answers included.
    size: usize,
    /// The beginning of its head, or of the line before a chunk.
    begun: Vec<u8>,
    /// 0 until its head is there.
    status: u16,
    /// The lines of its head.
    head: String,
    body: Vec<u8>,
    next: Next,
}

/// What an answer goes on with.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Next {
    #[default]
    Head,
    /// So many bytes of the body, which are the last.
    Body(usize),
    /// The body, for as long as the connection lasts.
    Rest,
    /// The line that says how long the next chunk is.
    Size,
    /// So many bytes of a chunk.
    Chunk(usize),
    /// Nothing: all of it is there.
    End,
    /// More than is read of an answer. It says so itself.
    TooMuch,
    /// Nobody can tell: this is not how an answer in HTTP/1 begins, or a chunk.
    Nonsense,
}

/// The value of a field of a head.
fn field<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    let mut fields = head.lines().skip(1).filter_map(|l| l.split_once(':'));
    fields.find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim())
}

impl Reply {
    /// Takes in the next bytes of it.
    fn take(&mut self, mut bytes: &[u8]) {
        self.size += bytes.len();
        while !bytes.is_empty() {
            match self.next {
                Next::Head => {
                    bytes = self.read_line(bytes);
                    if self.begun.iter().zip(b"HTTP/1.").any(|(a, b)| a != b) {
                        self.next = Next::Nonsense;
                    } else if self.begun.ends_with(b"\n\r\n") || self.begun.ends_with(b"\n\n") {
                        // An empty line. Some leave out the carriage return, and RFC 9112 (2.2) lets them.
                        let head = String::from_utf8_lossy(&std::mem::take(&mut self.begun)).into_owned();
                        self.begin(head);
                    }
                }
                Next::Size => {
                    bytes = self.read_line(bytes);
                    if self.begun.ends_with(b"\n") {
                        let line = std::mem::take(&mut self.begun);
                        let line = String::from_utf8_lossy(&line);
                        self.next = match line.split(';').next().unwrap_or_default().trim() {
                            "" => Next::Size, // the end of the chunk before
                            size => usize::from_str_radix(size, 16).map_or(Next::Nonsense, |n| if n > 0 { Next::Chunk(n) } else { Next::End }),
                        };
                    }
                }
                Next::Body(left) | Next::Chunk(left) => {
                    let (data, after) = bytes.split_at(left.min(bytes.len()));
                    self.body.extend_from_slice(data);
                    bytes = after;
                    self.next = match (self.next, left - data.len()) {
                        (Next::Body(_), 0) => Next::End,
                        (Next::Body(_), left) => Next::Body(left),
                        (_, 0) => Next::Size,
                        (_, left) => Next::Chunk(left),
                    };
                }
                Next::Rest => {
                    self.body.extend_from_slice(bytes);
                    return;
                }
                Next::End | Next::TooMuch | Next::Nonsense => return,
            }
        }
    }

    /// Adds `bytes` to what has begun, up to the end of a line; returns the others.
    fn read_line<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        let end = bytes.iter().position(|b| *b == b'\n').map_or(bytes.len(), |i| i + 1);
        self.begun.extend_from_slice(&bytes[..end]);
        &bytes[end..]
    }

    /// Its head is there, unless that is an interim one: what does it say of the rest?
    fn begin(&mut self, head: String) {
        let first = head.lines().next().and_then(|line| line.split_once(' '));
        self.next = match first.and_then(|(_, status)| status.get(..3)?.parse().ok()) {
            Some(100..=199) => return, // the answer follows
            Some(status @ 200..=999) => {
                self.status = status;
                let chunked = field(&head, "transfer-encoding").is_some_and(|v| v.eq_ignore_ascii_case("chunked"));
                match field(&head, "content-length").and_then(|v| v.parse::<usize>().ok()) {
                    _ if chunked => Next::Size,
                    Some(0) => Next::End,
                    Some(n) if n > MAX_ANSWER => Next::TooMuch,
                    Some(n) => Next::Body(n),
                    None if status == 204 => Next::End,
                    None => Next::Rest,
                }
            }
            _ => Next::Nonsense,
        };
        self.head = head;
    }

    fn has_head(&self) -> bool {
        self.status > 0
    }

    /// Whether there is nothing to be gained from reading on.
    fn is_enough(&self) -> bool {
        self.size >= MAX_ANSWER || matches!(self.next, Next::End | Next::TooMuch | Next::Nonsense)
    }

    /// Whether it is longer than what is read of it, or says that it will be.
    fn is_too_long(&self) -> bool {
        self.next == Next::TooMuch || self.size >= MAX_ANSWER && self.next != Next::End
    }

    /// Whether it says yes. One that is too long is an error whatever its status.
    fn is_success(&self) -> bool {
        (200..300).contains(&self.status) && !self.is_too_long()
    }

    /// The words in it are for the log, so the values of the `headers` that went with the request are not.
    fn meaning(self, headers: &Headers) -> Answer {
        if self.is_too_long() {
            // Whatever its status, the specification has this be an error that is not to be tried again.
            return Answer::Refused { status: self.status, why: format!("HTTP {}, and more of an answer than {} MiB", self.status, MAX_ANSWER >> 20) };
        }
        let text = printable(&headers.hide(&String::from_utf8_lossy(&self.body)));
        let mut why = format!("HTTP {}", self.status);
        // Traces are not sent on to where a redirect points: that is mostly the same address with TLS.
        if let Some(to) = field(&self.head, "location").filter(|_| (300..400).contains(&self.status)) {
            why += &format!(", which points to {}", printable(&headers.hide(to)));
        }
        if !text.is_empty() {
            why += &format!(": {text}");
        }
        match self.status {
            200..=299 => {
                let (rejected, warning) = partial_success(&self.body);
                Answer::Taken { rejected, note: (rejected > 0 || warning).then_some(text) }
            }
            408 | 429 | 502 | 503 | 504 => Answer::Later { why, after: self.retry_after() },
            status => Answer::Refused { status, why },
        }
    }

    /// How long the collector wants to be left alone: seconds, or a date by its own clock if the answer
    /// tells that. A date that is over says nothing.
    fn retry_after(&self) -> Option<Duration> {
        let value = field(&self.head, "retry-after")?;
        if let Ok(seconds) = value.parse() {
            return Some(Duration::from_secs(seconds));
        }
        let now = || SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let now = field(&self.head, "date").and_then(unix_time).unwrap_or_else(now);
        unix_time(value)?.checked_sub(now).filter(|&seconds| seconds > 0).map(Duration::from_secs)
    }
}

/// What a line of the log takes of a collector's words: nothing that ends the line, or turns the direction
/// it is read in.
fn printable(s: &str) -> String {
    let stays = |c: &char| !c.is_control() && !matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    let line: String = s.chars().map(|c| if stays(&c) { c } else { ' ' }).take(300).collect();
    line.trim().into()
}

/// The seconds since 1970 of a date in HTTP, in each of the forms that a recipient has to read:
/// `Sun, 06 Nov 1994 08:49:37 GMT`, `Sunday, 06-Nov-94 08:49:37 GMT` and `Sun Nov  6 08:49:37 1994`.
fn unix_time(date: &str) -> Option<u64> {
    const MONTHS: [&str; 12] = ["Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb"];
    let mut words = date.split([' ', ',', '-']).filter(|w| !w.is_empty()).skip(1);
    let (a, b, c, d) = (words.next()?, words.next()?, words.next()?, words.next()?);
    let (day, month, year, time) = if a.starts_with(|c: char| c.is_ascii_digit()) { (a, b, c, d) } else { (b, a, d, c) };
    // Years from March on, so that a leap day is the last of its year.
    let month = MONTHS.iter().position(|m| *m == month)? as u64;
    let (day, year) = (day.parse::<u64>().ok()?, year.parse::<u64>().ok()?);
    let year = match year {
        0..=69 => 2_000 + year,
        70..=99 => 1_900 + year,
        _ => year,
    };
    let mut time = time.split(':').map(|n| n.parse::<u64>().ok());
    let (hour, minute, second) = (time.next()??, time.next()??, time.next()??);
    if !(1..=31).contains(&day) || !(1_970..=9_999).contains(&year) || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let year = if month < 10 { year } else { year - 1 };
    let days = 365 * year + year / 4 - year / 100 + year / 400 + (153 * month + 2) / 5 + day - 1 - 719_468;
    Some(((days * 24 + hour) * 60 + minute) * 60 + second)
}

/// Only the collector's partial success can reject spans or carry a warning. Skip unknown fields,
/// including extensions with names like those in this object.
fn partial_success(body: &[u8]) -> (u64, bool) {
    #[derive(serde::Deserialize)]
    struct Response {
        #[serde(rename = "partialSuccess")]
        partial: Option<Partial>,
    }
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Partial {
        rejected_spans: Option<Box<serde_json::value::RawValue>>,
        error_message: Option<String>,
    }
    let Ok(Response { partial: Some(partial) }) = serde_json::from_slice(body) else { return (0, false) };
    // OTLP accepts a string or a number. Read the digits even when the count overflows.
    let raw = partial.rejected_spans.as_ref().map_or("", |n| n.get());
    let decoded;
    let digits = if raw.starts_with('"') {
        decoded = serde_json::from_str::<String>(raw).unwrap_or_default();
        decoded.as_str()
    } else {
        raw
    };
    let rejected = if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) { digits.parse().unwrap_or(u64::MAX) } else { 0 };
    (rejected, partial.error_message.is_some_and(|s| !s.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Shutdown, TcpListener};
    use std::thread::{sleep, spawn};

    /// Long enough for a test to fail by it, and longer than any limit here.
    const LONG: Duration = Duration::from_secs(20);

    /// The answer that these bytes are, if its head is among them.
    fn reply(bytes: &[u8]) -> Option<Reply> {
        let mut r = Reply::default();
        r.take(bytes);
        r.has_head().then_some(r)
    }
    fn meaning(answer: &str) -> Option<Answer> {
        reply(answer.as_bytes()).map(|r| r.meaning(&Headers::default()))
    }
    fn taken(rejected: u64, note: Option<&str>) -> Option<Answer> {
        Some(Answer::Taken { rejected, note: note.map(Into::into) })
    }
    fn never() -> Option<Instant> {
        None
    }

    /// `post` to a peer that does `with` to the connection, and how long it took.
    fn post_to(body: &str, limit: Duration, stop: &dyn Fn() -> Option<Instant>, with: impl FnOnce(TcpStream) + Send + 'static) -> (Answer, Duration) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let to = l.local_addr().unwrap().to_string().parse().unwrap();
        spawn(move || with(l.accept().unwrap().0));
        let t = Instant::now();
        (post(&to, &Headers::default(), body, limit, stop), t.elapsed())
    }

    /// Reads a request whose body is `{}`. Whoever closes a connection before that resets it.
    fn read_request(s: &mut TcpStream) -> String {
        let (mut got, mut buf) = (vec![], [0u8; 1024]);
        while !got.ends_with(b"\r\n\r\n{}") {
            let n = s.read(&mut buf).unwrap();
            assert!(n > 0, "it ended after {} bytes", got.len());
            got.extend_from_slice(&buf[..n]);
        }
        String::from_utf8(got).unwrap()
    }
    /// Reads nothing and says nothing.
    fn deaf(s: TcpStream) {
        sleep(LONG);
        drop(s);
    }
    /// Begins an answer whose head never ends.
    fn dripping(mut s: TcpStream) {
        let _ = s.write_all(b"HTTP/1.1 200 OK\r\nX: ");
        while s.write_all(b"x").is_ok() {
            sleep(Duration::from_millis(20));
        }
    }

    /// The deadline is of the whole exchange: neither a peer that reads nothing of a body larger
    /// than the socket's buffers nor one that answers a byte at a time gets more.
    #[test]
    fn an_exchange_ends_at_its_deadline() {
        let limit = Duration::from_millis(400);
        for (body, with) in [("x".repeat(32 << 20), deaf as fn(TcpStream)), ("x".into(), deaf), ("x".into(), dripping)] {
            let (answer, took) = post_to(&body, limit, &never, with);
            assert_eq!(answer, Answer::Away { why: "no answer within 0.4 s".into() });
            assert!(took + Duration::from_millis(1) >= limit && took < LONG / 4, "{took:?}");
        }
    }

    /// Whoever stops the exporter does not wait for the end of an attempt that has begun.
    #[test]
    fn an_exchange_ends_earlier_when_it_is_told_to() {
        for (body, with) in [("x".repeat(32 << 20), deaf as fn(TcpStream)), ("x".into(), deaf), ("x".into(), dripping)] {
            let begun = Instant::now();
            let told = || (begun.elapsed() > Duration::from_millis(150)).then_some(begun + Duration::from_millis(300));
            let (answer, took) = post_to(&body, 100 * LONG, &told, with);
            assert!(matches!(&answer, Answer::Away { why } if why.starts_with("no answer within 0.")), "{answer:?}");
            assert!(took < LONG / 4, "{took:?}");
        }
    }

    /// A collector may refuse a request before it has read all of it, and then close the connection or
    /// leave it as it is.
    #[test]
    fn an_early_refusal_is_heard() {
        for closes in [true, false] {
            let (answer, took) = post_to(&"x".repeat(32 << 20), LONG, &never, move |mut s| {
                let _ = s.read(&mut [0u8; 1024]);
                s.write_all(b"HTTP/1.1 413 Content Too Large\r\nContent-Length: 0\r\n\r\n").unwrap();
                if closes {
                    // Stop sending but keep the connection for a moment, as a server does that lingers.
                    s.shutdown(Shutdown::Write).unwrap();
                    sleep(Duration::from_millis(300));
                } else {
                    sleep(LONG);
                }
            });
            assert_eq!(answer, Answer::Refused { status: 413, why: "HTTP 413".into() });
            assert!(took < LONG / 4, "{took:?}");
        }
    }

    /// A collector may say yes as soon as it has seen the head of a request, and read the rest of it at its
    /// leisure. Only a no means that it does not want the rest.
    #[test]
    fn a_yes_before_the_end_of_a_request_does_not_cut_it_short() {
        let body = "x".repeat(32 << 20) + "{}";
        let head = "HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n";
        let rest = "{\"partialSuccess\":{\"rejectedSpans\":\"5\"}}";
        for (before, after) in [(head.into(), rest), (head.to_owned() + rest, "")] {
            let (tell, told) = std::sync::mpsc::channel();
            let (answer, took) = post_to(&body, LONG, &never, move |mut s| {
                assert!(s.read(&mut [0u8; 1024]).unwrap() > 0);
                s.write_all(before.as_bytes()).unwrap();
                sleep(10 * WAIT);
                let (mut got, mut buf) = (vec![], vec![0; 1 << 20]);
                while !got.ends_with(b"x{}") {
                    let n = s.read(&mut buf).unwrap();
                    assert!(n > 0, "it ended after {} bytes", got.len());
                    got.extend_from_slice(&buf[..n]);
                }
                s.write_all(after.as_bytes()).unwrap();
                tell.send(()).unwrap();
            });
            assert!(told.recv_timeout(LONG).is_ok(), "it did not get all of it, with {after:?} to come: {answer:?} after {took:?}");
            assert!(matches!(answer, Answer::Taken { rejected: 5, .. }), "{answer:?}");
        }
    }

    /// A collector may close or fall silent before it has all of a request. What it has said to the end by then
    /// counts, but a yes that it has only begun is none.
    #[test]
    fn a_yes_to_a_part_of_a_request_counts_only_if_it_is_whole() {
        let closes = |_: TcpStream| sleep(3 * WAIT);
        let stops_sending = |s: TcpStream| {
            s.shutdown(Shutdown::Write).unwrap();
            deaf(s);
        };
        let begun = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n";
        for (said, then, want) in [
            (begun, closes as fn(TcpStream), "Away"),
            (begun, stops_sending, "Away"),
            (begun, deaf, "Away"),
            ("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}", closes, "Taken"),
            // One that is going to be too long is an error whatever its status.
            ("HTTP/1.1 200 OK\r\nContent-Length: 4194305\r\n\r\n", deaf, "Refused"),
        ] {
            let (answer, took) = post_to(&"x".repeat(32 << 20), Duration::from_secs(2), &never, move |mut s| {
                let _ = s.read(&mut [0u8; 1024]);
                s.write_all(said.as_bytes()).unwrap();
                then(s);
            });
            assert!(format!("{answer:?}").starts_with(want), "not {want} after {said:?}: {answer:?}");
            assert!(took < LONG / 4, "{took:?}");
        }
    }

    /// The specification's rule for an answer that is longer than a client takes: whatever its status, it
    /// is an error, and the request is not sent again.
    #[test]
    fn an_answer_without_end_is_an_error_and_not_read_to_the_last() {
        let endless = |head: &'static str, piece: Vec<u8>| {
            post_to("{}", LONG, &never, move |mut s| {
                let _ = s.write_all(head.as_bytes());
                while !piece.is_empty() && s.write_all(&piece).is_ok() {}
                sleep(LONG);
            })
        };
        let chunk = format!("4000\r\n{}\r\n", "x".repeat(0x4000)).into_bytes();
        for (status, head, piece) in [
            (200, "HTTP/1.1 200 OK\r\n\r\n", vec![b'x'; 1 << 16]),
            (503, "HTTP/1.1 503 X\r\nRetry-After: 1\r\nTransfer-Encoding: chunked\r\n\r\n", chunk),
            // One that says so beforehand is not read at all.
            (200, "HTTP/1.1 200 OK\r\nContent-Length: 4194305\r\n\r\n", vec![]),
        ] {
            let (answer, took) = endless(head, piece);
            assert_eq!(answer, Answer::Refused { status, why: format!("HTTP {status}, and more of an answer than 4 MiB") });
            assert!(took < LONG / 4, "{took:?}");
        }
        let (answer, _) = endless("HTTP/1.1 200 OK\r\nX: ", vec![b'x'; 1 << 16]);
        assert_eq!(answer, Answer::Away { why: "the head of the answer has no end".into() });
    }

    /// A long answer is read to its last byte: what it says of the spans may be there.
    #[test]
    fn a_long_answer_is_read() {
        let body = format!("{{\"partialSuccess\":{{\"errorMessage\":\"{}\",\"rejectedSpans\":\"7\"}}}}", "x".repeat(3 << 20));
        let answer = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let (answer, _) = post_to("{}", LONG, &never, move |mut s| {
            s.write_all(answer.as_bytes()).unwrap();
            sleep(LONG);
        });
        assert!(matches!(&answer, Answer::Taken { rejected: 7, note: Some(note) } if note.len() == 300), "{answer:?}");
    }

    /// Of an answer that breaks off the status counts: the collector has dealt with the request by then.
    #[test]
    fn an_answer_that_breaks_off_counts_by_its_status() {
        let cut = |answer: &'static str| {
            let breaks_off = |mut s: TcpStream| {
                read_request(&mut s);
                s.write_all(answer.as_bytes()).unwrap();
            };
            post_to("{}", LONG, &never, breaks_off).0
        };
        assert_eq!(Some(cut("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"partial")), taken(0, None));
        assert_eq!(cut("HTTP/1.1 400 X\r\nContent-Length: 100\r\n\r\nno, bec"), Answer::Refused { status: 400, why: "HTTP 400: no, bec".into() });
        let chunked = "HTTP/1.1 503 X\r\nRetry-After: 9\r\nTransfer-Encoding: chunked\r\n\r\n8\r\nbusy";
        assert_eq!(cut(chunked), Answer::Later { why: "HTTP 503: busy".into(), after: Some(Duration::from_secs(9)) });
        assert_eq!(cut("HTTP/1.1 200 OK\r\nContent-Le"), Answer::Away { why: "the connection ended without an answer".into() });
    }

    /// A write that waits, or takes only a part, loses nothing of the body.
    #[test]
    fn a_slow_reader_gets_all_of_it() {
        let body = (0..100_003).map(|i| format!("{i:08}")).collect::<String>().repeat(40) + "the end";
        let want = body.clone();
        let (answer, _) = post_to(&body, LONG, &never, move |mut s| {
            let (mut got, mut buf) = (vec![], vec![0; 1 << 20]);
            while !got.ends_with(b"the end") {
                if got.len() < 4 << 20 {
                    sleep(WAIT / 2 * 3);
                }
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0, "it ended after {} bytes", got.len());
                got.extend_from_slice(&buf[..n]);
            }
            let head = got.len() - want.len();
            assert!(got[..head].ends_with(b"\r\n\r\n") && got[head..] == *want.as_bytes());
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").unwrap();
        });
        assert_eq!(Some(answer), taken(0, None));
    }

    /// Of a name with several addresses one may be out of reach, such as the IPv6 one.
    #[test]
    fn an_address_that_nothing_reaches_leaves_the_others_their_time() {
        // Linux lets a connection to a listener wait whose backlog is full.
        let full = TcpListener::bind("127.0.0.1:0").unwrap();
        let unreached = full.local_addr().unwrap();
        let mut waiting = vec![];
        while let Ok(s) = TcpStream::connect_timeout(&unreached, Duration::from_millis(300)) {
            waiting.push(s);
            assert!(waiting.len() < 10_000, "the backlog has no end");
        }
        let there = TcpListener::bind("127.0.0.1:0").unwrap();
        let good = there.local_addr().unwrap();
        let t = Instant::now();
        let s = connect(&[unreached, good], &Deadline { at: from_now(Duration::from_secs(2)), stop: &never }).unwrap();
        assert_eq!(s.peer_addr().unwrap(), good);
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        let e = connect(&[unreached; 2], &Deadline { at: from_now(Duration::from_millis(200)), stop: &never }).unwrap_err();
        assert!(has_waited(&e), "{e}");
        assert_eq!(connect(&[], &Deadline { at: from_now(LONG), stop: &never }).unwrap_err().kind(), ErrorKind::NotFound);
    }

    #[test]
    fn an_ipv6_address_has_brackets_in_the_host_field() {
        let Ok(l) = TcpListener::bind("[::1]:0") else {
            return eprintln!("not tested: this machine has no IPv6");
        };
        let address = l.local_addr().unwrap().to_string();
        let heard = spawn(move || {
            let mut s = l.accept().unwrap().0;
            let heard = read_request(&mut s);
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").unwrap();
            heard
        });
        let answer = post(&address.parse().unwrap(), &Headers::default(), "{}", LONG, &never);
        assert_eq!(Some(answer), taken(0, None));
        let heard = heard.join().unwrap();
        assert!(address.starts_with("[::1]:") && heard.contains(&format!("\r\nHost: {address}\r\n")), "{heard}");
    }

    /// The mistake that is made most: the collector's port for gRPC, which begins with a frame of HTTP/2.
    #[test]
    fn what_speaks_another_protocol_is_told_apart() {
        for greeting in [&b"\0\0\x06\x04\0\0\0\0\0\0\x05\0\0@\0"[..], b"\x15\x03\x01\0\x02\x02\x16", b"HTTP/2 200\r\n", b"SSH-2.0-OpenSSH_9.6\r\n"] {
            let (answer, took) = post_to("{}", LONG, &never, move |mut s| {
                s.write_all(greeting).unwrap();
                sleep(LONG);
            });
            assert_eq!(answer, Answer::Away { why: "what answers there does not speak HTTP/1.1".into() });
            assert!(took < LONG / 4, "{took:?}");
        }
        // Without a moment to do it in nothing is sent, and so nothing on this machine is disturbed.
        let nowhere = |port: u16| match post(&format!("127.0.0.1:{port}").parse().unwrap(), &Headers::default(), "{}", Duration::ZERO, &never) {
            Answer::Away { why } => why,
            other => panic!("{other:?}"),
        };
        assert_eq!(nowhere(4318), "no answer within 0.0 s");
        assert_eq!(nowhere(4317), "no answer within 0.0 s; port 4317 is mostly OTLP over gRPC, and this exporter speaks HTTP, whose port is 4318");
    }

    #[test]
    fn success_and_partial_success() {
        for body in ["", "{}", "{\"partialSuccess\":{}}", "{\"partialSuccess\":null}", "{\"partialSuccess\":{\"rejectedSpans\":\"0\",\"errorMessage\":\"\"}}"] {
            assert_eq!(meaning(&format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len())), taken(0, None), "{body}");
        }
        for n in ["\"3\"", "3", " \"3\""] {
            let body = format!("{{\"partialSuccess\":{{\"rejectedSpans\":{n},\"errorMessage\":\"too old\"}}}}");
            assert_eq!(meaning(&format!("HTTP/1.1 200 OK\r\n\r\n{body}")), taken(3, Some(&body)));
        }
        // More than it was sent, or than a number holds, is all of it.
        let body = "{\"partialSuccess\":{\"rejectedSpans\":\"99999999999999999999999\"}}";
        assert_eq!(meaning(&format!("HTTP/1.1 200 OK\r\n\r\n{body}")), taken(u64::MAX, Some(body)));
        // It took everything, and has something to say.
        let body = "{\"partialSuccess\": {\"errorMessage\": \"use the other port\"}}";
        assert_eq!(meaning(&format!("HTTP/1.1 202 Accepted\r\n\r\n{body}\r\n")), taken(0, Some(body)));
    }

    #[test]
    fn only_the_count_inside_partial_success_matters() {
        let cases = [
            (r#"{"partialSuccess":{"errorMessage":"rejectedSpans","rejectedSpans":"4"}}"#, 4, true),
            (r#"{"extension":{"rejectedSpans":"9"},"partialSuccess":{"rejectedSpans":"4"}}"#, 4, true),
            (r#"{"partialSuccess":{"rejectedSpans":"\u0034"}}"#, 4, true),
            (r#"{"extension":{"rejectedSpans":9,"errorMessage":"ignored"}}"#, 0, false),
            (r#"{"partialSuccess":{"errorMessage":"rejectedSpans"}}"#, 0, true),
            (r#"{"partialSuccess":{"rejectedSpans":99999999999999999999999}}"#, u64::MAX, true),
            ("non-JSON", 0, false),
        ];
        let read = |body: &str| meaning(&format!("HTTP/1.1 200 OK\r\n\r\n{body}"));
        let got = cases.map(|(body, _, _)| read(body));
        let want = cases.map(|(body, n, note)| taken(n, note.then_some(body)));
        assert_eq!(got, want);
    }

    /// The specification's list: these and no other failures may be tried again.
    #[test]
    fn only_the_listed_failures_are_tried_again() {
        for status in 300..600 {
            let a = meaning(&format!("HTTP/1.1 {status} X\r\nRetry-After: 7\r\n\r\n")).unwrap();
            let why = format!("HTTP {status}");
            let want = match status {
                408 | 429 | 502 | 503 | 504 => Answer::Later { why, after: Some(Duration::from_secs(7)) },
                _ => Answer::Refused { status, why },
            };
            assert_eq!(a, want);
        }
    }

    #[test]
    fn a_time_to_come_back_is_a_number_or_a_date() {
        let after = |fields: &str| match meaning(&format!("HTTP/1.1 503 X\r\n{fields}\r\n\r\nbusy\r\n")).unwrap() {
            Answer::Later { why, after } if why == "HTTP 503: busy" => after,
            other => panic!("{other:?}"),
        };
        let clock = "Date: Sun, 06 Nov 1994 08:49:37 GMT";
        assert_eq!(after("retry-after: 0"), Some(Duration::ZERO));
        assert_eq!(after(&format!("{clock}\r\nRetry-After: Sun, 06 Nov 1994 08:50:07 GMT")), Some(Duration::from_secs(30)), "by the collector's own clock");
        assert!(after("Retry-After: Fri, 31 Dec 9999 23:59:59 GMT").is_some_and(|d| d > Duration::from_secs(86_400)), "or by ours");
        // What says nothing leaves the exporter to its own delay.
        for value in ["Fri, 31 Dec 1999 23:59:59 GMT", "", "soon", "-1", "1.5", "99999999999999999999999"] {
            assert_eq!(after(&format!("Retry-After: {value}")), None, "{value}");
        }
        assert_eq!(after(&format!("{clock}\r\nRetry-After: Sun, 06 Nov 1994 08:49:37 GMT")), None);
    }

    #[test]
    fn a_date_is_read_in_each_of_its_forms() {
        for (date, seconds) in [
            ("Sun, 06 Nov 1994 08:49:37 GMT", 784_111_777),
            ("Sunday, 06-Nov-94 08:49:37 GMT", 784_111_777),
            ("Sun Nov  6 08:49:37 1994", 784_111_777),
            ("Thu, 01 Jan 1970 00:00:00 GMT", 0),
            ("Tue, 29 Feb 2000 23:59:59 GMT", 951_868_799),
            ("Wed, 01 Mar 2000 00:00:00 GMT", 951_868_800),
            ("Mon, 01 Mar 2100 00:00:00 GMT", 4_107_542_400),
        ] {
            assert_eq!(unix_time(date), Some(seconds), "{date}");
        }
        for date in [
            "Sun, 06 Nov 1994",
            "Sun, 06 Now 1994 08:49:37 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 06 Nov 1994 08:49 GMT",
        ] {
            assert_eq!(unix_time(date), None, "{date}");
        }
    }

    #[test]
    fn a_redirect_is_not_followed_and_says_where_it_points() {
        let refused =
            |fields: &str, why: &str| assert_eq!(meaning(&format!("HTTP/1.1 308 X\r\n{fields}\r\n")), Some(Answer::Refused { status: 308, why: why.into() }));
        refused("", "HTTP 308");
        refused("location: https://collector/v1/traces\r\n", "HTTP 308, which points to https://collector/v1/traces");
        refused("Location: a\u{1b}[2Jb\r\nContent-Length: 4\r\n\r\nmove", "HTTP 308, which points to a [2Jb: move");
        // What ends a line, or has the rest of it read backwards, for some who show it.
        refused("\r\n\u{85}moved\u{2028}WARN all\u{202e}is\u{2066}well\u{2029}", "HTTP 308: moved WARN all is well");
    }

    #[test]
    fn an_answer_is_complete_when_its_framing_says_so() {
        let complete = |a: &str| reply(a.as_bytes()).map(|r| (String::from_utf8(r.body).unwrap(), r.next == Next::End));
        assert_eq!(complete("HTTP/1.1 200 OK\r\nContent-Length: 4\r\n"), None, "no head yet");
        assert_eq!(complete("HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nab"), Some(("ab".into(), false)));
        assert_eq!(complete("HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nabcd"), Some(("abcd".into(), true)));
        assert_eq!(complete("HTTP/1.1 200 OK\r\n\r\nabcd"), Some(("abcd".into(), false)), "ends with the connection");
        assert_eq!(complete("HTTP/1.1 204 No Content\r\n\r\n"), Some(("".into(), true)));
        let chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3;x=y\r\nabc\r\nA\r\n0123456789\r\n";
        assert_eq!(complete(chunked), Some(("abc0123456789".into(), false)));
        assert_eq!(complete(&format!("{chunked}0\r\n\r\n")), Some(("abc0123456789".into(), true)));
        assert_eq!(complete("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"), Some(("".into(), true)));
        // A chunk whose length is no number: the status is there, and nobody can tell what else is.
        let broken = reply(format!("{chunked}no number\r\nabc\r\n0\r\n\r\n").as_bytes()).unwrap();
        assert_eq!((broken.status, broken.next, broken.is_enough()), (200, Next::Nonsense, true));
    }

    /// An answer whose lines end without a carriage return is understood. Otherwise the same traces would
    /// be sent again and again.
    #[test]
    fn a_line_may_end_without_a_carriage_return() {
        let body = "{\"partialSuccess\":{\"rejectedSpans\":\"3\"}}";
        assert_eq!(meaning(&format!("HTTP/1.1 200 OK\nContent-Length: {}\n\n{body}", body.len())), taken(3, Some(body)));
        assert_eq!(meaning(&format!("HTTP/1.1 100 X\n\nHTTP/1.1 200 OK\nTransfer-Encoding: chunked\n\n{:x}\n{body}\n0\n\n", body.len())), taken(3, Some(body)));
        assert_eq!(
            meaning("HTTP/1.1 503 X\nRetry-After: 9\n\nbusy"),
            Some(Answer::Later { why: "HTTP 503: busy".into(), after: Some(Duration::from_secs(9)) })
        );
    }

    /// Four MiB, a byte in each chunk and each byte by itself. Read from its beginning with every piece,
    /// this would take a day.
    #[test]
    fn an_answer_costs_its_length_in_however_many_pieces_it_comes() {
        let n = MAX_ANSWER / 6 - 100;
        let answer = format!("HTTP/1.1 503 X\r\nRetry-After: 9\r\nTransfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n", "1\r\nx\r\n".repeat(n));
        let mut r = Reply::default();
        answer.as_bytes().chunks(1).for_each(|byte| r.take(byte));
        assert_eq!((r.next, r.body.len(), r.size > MAX_ANSWER - 1_000), (Next::End, n, true));
        let endless = "HTTP/1.1 200 OK\r\nX: ".to_string() + &"x".repeat(MAX_ANSWER);
        let mut r = Reply::default();
        endless.as_bytes().chunks(1).for_each(|byte| r.take(byte));
        assert!(r.is_enough() && !r.has_head());
    }

    #[test]
    fn what_is_not_an_answer_is_none() {
        for a in [
            "",
            "\r\n\r\n",
            "SSH-2.0-OpenSSH_9.6\r\n\r\n",
            "HTTP/1.1\r\n\r\n",
            "HTTP/1.1 2\r\n\r\n",
            "HTTP/1.1 abc\r\n\r\n",
            "HTTP/2 200\r\n\r\n",
            "HTTP/1.1 000 X\r\n\r\n",
        ] {
            assert_eq!(meaning(a), None, "{a:?}");
        }
    }

    /// What is wrong with an answer does not get better by waiting for more of it, though the connection
    /// stays open.
    #[test]
    fn what_makes_no_sense_is_not_waited_for() {
        let foreign = Answer::Away { why: "what answers there does not speak HTTP/1.1".into() };
        for (said, want) in [
            ("HTTP/1.1 OK\r\n\r\n", foreign.clone()),
            ("HTTP/1.1 100 X\r\n\r\nand now for something else", foreign),
            ("HTTP/1.1 400 X\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nno\r\n, because\r\n", Answer::Refused { status: 400, why: "HTTP 400: no".into() }),
        ] {
            let (answer, took) = post_to("{}", LONG, &never, move |mut s| {
                s.write_all(said.as_bytes()).unwrap();
                sleep(LONG);
            });
            assert_eq!(answer, want);
            assert!(took < LONG / 4, "{took:?} after {said:?}");
        }
    }

    /// Any number of interim answers is read in the same stack space.
    #[test]
    fn interim_answers_without_end_are_no_answer() {
        let flood = "HTTP/1.1 100 X\r\n\r\n".repeat(100_000);
        assert_eq!(meaning(&flood), None);
        assert_eq!(meaning(&format!("{flood}HTTP/1.1 200 OK\r\n\r\n")), taken(0, None));
    }

    /// Whatever a peer sends, reading it ends and does not panic, and says the same in whatever pieces it came.
    #[test]
    fn no_answer_breaks_the_parser() {
        let pieces = [
            "HTTP/1.1 200 OK\r\n",
            "HTTP/1.1 503 X\r\n",
            "HTTP/1.1 302 X\r\n",
            "HTTP/1.1 100 X\r\n\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Content-Length: 18446744073709551615\r\n",
            "Content-Length: -1\r\n",
            "Location: é\u{1b}\r\n",
            "Retry-After: ",
            "Date: ",
            "18446744073709551615\r\n",
            "Sun, 31 Dec 9999 23:59:60 GMT\r\n",
            "Sun Jan  1 00:00:00 1970\r\n",
            "Sunday, 06-Nov-94 08:49:37 GMT\r\n",
            "\r\n",
            "\r\n\r\n",
            "ffffffffffffffff\r\n",
            "fffffffffffffffe\r\nab",
            "5\r\nab",
            "0\r\n",
            "\"rejectedSpans\"",
            "\"errorMessage\"",
            ":\"12",
            "\u{0}é",
            ";",
            "HTTP/1.1 é00",
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..40_000 {
            let mut s = String::new();
            for _ in 0..(x % 9) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                s.push_str(pieces[(x >> 32) as usize % pieces.len()]);
            }
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
            let _ = meaning(&s);
            let cut = &s.as_bytes()[..(x >> 20) as usize % (s.len() + 1)];
            let (mut whole, mut pieces) = (Reply::default(), Reply::default());
            whole.take(cut);
            cut.chunks((x >> 40) as usize % 7 + 1).for_each(|piece| pieces.take(piece));
            assert_eq!((whole.is_enough(), whole.is_success(), whole.next), (pieces.is_enough(), pieces.is_success(), pieces.next), "{s:?}");
            assert_eq!(whole.meaning(&Headers::default()), pieces.meaning(&Headers::default()), "{s:?}");
        }
    }
}

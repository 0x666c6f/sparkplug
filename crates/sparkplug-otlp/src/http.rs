//! One request to the collector, and what its answer means for the spans in it (the OTLP
//! specification's "OTLP/HTTP Response").
//!
//! HTTP/1.1 with a connection per request: there is at most one a second, mostly to a collector on
//! the same machine. Everything ends at a deadline, however slowly the other side reads or writes.
use std::borrow::Cow;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use crate::Endpoint;

/// The most that is read of an answer. A collector's is a few bytes.
const MAX_ANSWER: usize = 64 << 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The collector has the spans, except `rejected` of them, which it will not take.
    Taken { rejected: u64, note: String },
    /// No answer, or one that says to come back: the same request may be sent again.
    Later { why: String, after: Option<Duration> },
    /// The collector will not take this request, however often it is sent.
    Refused { why: String },
}

/// Sends `body` and returns what became of it, within `limit`.
pub(crate) fn post(to: &Endpoint, body: &str, limit: Duration) -> Answer {
    let mut answer = Vec::new();
    let r = exchange(to, body, Instant::now() + limit, &mut answer);
    match (parse(&answer), r) {
        (Some(reply), _) => reply.meaning(),
        (None, Err(e)) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
            Answer::Later { why: format!("no answer within {:.1} s", limit.as_secs_f64()), after: None }
        }
        (None, Err(e)) => Answer::Later { why: e.to_string(), after: None },
        (None, Ok(())) => Answer::Later { why: "the connection ended without an answer".into(), after: None },
    }
}

fn exchange(to: &Endpoint, body: &str, deadline: Instant, answer: &mut Vec<u8>) -> io::Result<()> {
    let mut s = connect(to, deadline)?;
    s.set_nodelay(true)?;
    let head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: sparkplug-otlp/{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        to.path,
        to.authority(),
        env!("CARGO_PKG_VERSION"),
        body.len()
    );
    let sent = send(&mut s, head.as_bytes(), deadline).and_then(|()| send(&mut s, body.as_bytes(), deadline));
    // A collector that refuses a request may answer before it has read all of it, and close: what
    // it said counts more than the write that failed.
    let received = receive(&mut s, deadline, answer);
    sent.and(received)
}

/// The time to the deadline, which no wait may pass.
fn left(deadline: Instant) -> io::Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left < Duration::from_millis(1) {
        return Err(ErrorKind::TimedOut.into());
    }
    Ok(left)
}

fn connect(to: &Endpoint, deadline: Instant) -> io::Result<TcpStream> {
    let mut last = io::Error::new(ErrorKind::NotFound, "the host has no address");
    for addr in (to.host.as_str(), to.port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&addr, left(deadline)?) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn send(s: &mut TcpStream, mut bytes: &[u8], deadline: Instant) -> io::Result<()> {
    while !bytes.is_empty() {
        s.set_write_timeout(Some(left(deadline)?))?;
        match s.write(bytes) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn receive(s: &mut TcpStream, deadline: Instant, answer: &mut Vec<u8>) -> io::Result<()> {
    let mut buf = [0u8; 4096];
    while answer.len() < MAX_ANSWER && !parse(answer).is_some_and(|r| r.complete) {
        s.set_read_timeout(Some(left(deadline)?))?;
        match s.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => answer.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// An answer as far as it has arrived: at least its head.
#[derive(Debug, PartialEq, Eq)]
struct Reply {
    status: u16,
    retry_after: Option<Duration>,
    body: Vec<u8>,
    /// Nothing more belongs to it.
    complete: bool,
}

/// `None` until the head is there, and for what is not HTTP.
fn parse(bytes: &[u8]) -> Option<Reply> {
    let (mut status, mut head, mut rest) = split_head(bytes)?;
    while (100..200).contains(&status) {
        (status, head, rest) = split_head(rest)?; // interim: the answer follows
    }
    let field = |name: &str| {
        let value = |l: &'_ str| l.split_once(':').filter(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim().to_string());
        head.split("\r\n").skip(1).find_map(value)
    };
    // A date is allowed here too; it counts as nothing said, and the exporter's own delay applies.
    let retry_after = field("retry-after").and_then(|v| v.parse().ok()).map(Duration::from_secs);
    let (body, complete) = if field("transfer-encoding").is_some_and(|v| v.eq_ignore_ascii_case("chunked")) {
        dechunk(rest)
    } else {
        match field("content-length").and_then(|v| v.parse::<usize>().ok()) {
            Some(n) => (rest[..n.min(rest.len())].to_vec(), rest.len() >= n),
            None => (rest.to_vec(), status == 204), // ends with the connection
        }
    };
    Some(Reply { status, retry_after, body, complete })
}

/// The status of a head, its lines, and what follows it.
fn split_head(bytes: &[u8]) -> Option<(u16, Cow<'_, str>, &[u8])> {
    let end = find(bytes, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&bytes[..end]);
    let (version, status) = head.split("\r\n").next()?.split_once(' ')?;
    if !version.starts_with("HTTP/1.") {
        return None;
    }
    let status = status.get(..3)?.parse().ok()?;
    Some((status, head, &bytes[end + 4..]))
}

/// The data of a chunked body as far as it has arrived, and whether its last chunk has.
fn dechunk(mut b: &[u8]) -> (Vec<u8>, bool) {
    let mut data = Vec::new();
    while let Some(eol) = find(b, b"\r\n") {
        let line = String::from_utf8_lossy(&b[..eol]);
        let Ok(size) = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16) else { break };
        b = &b[eol + 2..];
        if size == 0 {
            return (data, true);
        }
        data.extend_from_slice(&b[..size.min(b.len())]);
        match size.checked_add(2).and_then(|n| b.get(n..)) {
            Some(rest) => b = rest,
            None => break,
        }
    }
    (data, false)
}

fn find(b: &[u8], what: &[u8]) -> Option<usize> {
    b.windows(what.len()).position(|w| w == what)
}

impl Reply {
    fn meaning(self) -> Answer {
        let text: String = String::from_utf8_lossy(&self.body).chars().map(|c| if c.is_control() { ' ' } else { c }).take(300).collect();
        let why = if text.trim().is_empty() { format!("HTTP {}", self.status) } else { format!("HTTP {}: {}", self.status, text.trim()) };
        match self.status {
            200..=299 => Answer::Taken { rejected: rejected_spans(&self.body), note: text.trim().to_string() },
            408 | 429 | 502 | 503 | 504 => Answer::Later { why, after: self.retry_after },
            _ => Answer::Refused { why },
        }
    }
}

/// `partialSuccess.rejectedSpans` of an answer, 0 if it has none. JSON of 64-bit integers is a
/// string or a number.
fn rejected_spans(body: &[u8]) -> u64 {
    let key = b"\"rejectedSpans\"";
    let Some(at) = find(body, key) else { return 0 };
    let digits = body[at + key.len()..].iter().skip_while(|c| b" \t\r\n:\"".contains(c)).take_while(|c| c.is_ascii_digit());
    digits.fold(0u64, |n, d| n.saturating_mul(10).saturating_add((d - b'0') as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meaning(answer: &str) -> Option<Answer> {
        parse(answer.as_bytes()).map(Reply::meaning)
    }
    fn taken(rejected: u64, note: &str) -> Option<Answer> {
        Some(Answer::Taken { rejected, note: note.into() })
    }

    /// `post` to a peer that does `with` to the connection.
    fn post_to(body: &str, limit: Duration, with: fn(TcpStream)) -> (Answer, Duration) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let to = l.local_addr().unwrap().to_string().parse().unwrap();
        std::thread::spawn(move || with(l.accept().unwrap().0));
        let t = Instant::now();
        (post(&to, body, limit), t.elapsed())
    }

    /// The deadline is of the whole exchange: neither a peer that reads nothing of a body larger
    /// than the socket's buffers nor one that answers a byte at a time gets more.
    #[test]
    fn an_exchange_ends_at_its_deadline() {
        let limit = Duration::from_millis(400);
        let deaf = |s: TcpStream| {
            std::thread::sleep(Duration::from_secs(5));
            drop(s);
        };
        let dripping = |mut s: TcpStream| {
            while s.write_all(b"H").is_ok() {
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        for (body, with) in [("x".repeat(32 << 20), deaf as fn(TcpStream)), ("x".into(), dripping)] {
            let (answer, took) = post_to(&body, limit, with);
            assert_eq!(answer, Answer::Later { why: "no answer within 0.4 s".into(), after: None });
            assert!(took >= limit && took < Duration::from_secs(4), "{took:?}");
        }
    }

    /// A collector may refuse a request before it has read all of it.
    #[test]
    fn an_early_refusal_is_heard() {
        let (answer, _) = post_to(&"x".repeat(32 << 20), Duration::from_secs(10), |mut s| {
            let mut head = [0u8; 1024];
            let _ = s.read(&mut head);
            s.write_all(b"HTTP/1.1 413 Content Too Large\r\nContent-Length: 0\r\n\r\n").unwrap();
            // Stop sending but keep the connection for a moment, as a server does that lingers.
            s.shutdown(std::net::Shutdown::Write).unwrap();
            std::thread::sleep(Duration::from_millis(300));
        });
        assert_eq!(answer, Answer::Refused { why: "HTTP 413".into() });
    }

    #[test]
    fn success_and_partial_success() {
        assert_eq!(meaning("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"), taken(0, "{}"));
        assert_eq!(meaning("HTTP/1.1 200 OK\r\n\r\n"), taken(0, ""));
        for n in ["\"3\"", "3", " \"3\""] {
            let body = format!("{{\"partialSuccess\":{{\"rejectedSpans\":{n},\"errorMessage\":\"too old\"}}}}");
            assert_eq!(meaning(&format!("HTTP/1.1 200 OK\r\n\r\n{body}")), taken(3, &body));
        }
        assert_eq!(meaning("HTTP/1.1 200 OK\r\n\r\n{\"partialSuccess\":{\"rejectedSpans\":\"99999999999999999999999\"}}").unwrap(), {
            taken(u64::MAX, "{\"partialSuccess\":{\"rejectedSpans\":\"99999999999999999999999\"}}").unwrap()
        });
    }

    /// The specification's list: these and no other failures may be tried again.
    #[test]
    fn only_the_listed_failures_are_tried_again() {
        for status in 300..600 {
            let a = meaning(&format!("HTTP/1.1 {status} X\r\nRetry-After: 7\r\n\r\n")).unwrap();
            let why = format!("HTTP {status}");
            let want = match status {
                408 | 429 | 502 | 503 | 504 => Answer::Later { why, after: Some(Duration::from_secs(7)) },
                _ => Answer::Refused { why },
            };
            assert_eq!(a, want);
        }
        // A date instead of seconds: the exporter's own delay.
        let dated = meaning("HTTP/1.1 503 X\r\nretry-after: Fri, 31 Dec 1999 23:59:59 GMT\r\n\r\nbusy\r\n").unwrap();
        assert_eq!(dated, Answer::Later { why: "HTTP 503: busy".into(), after: None });
    }

    #[test]
    fn an_answer_is_complete_when_its_framing_says_so() {
        let complete = |a: &str| parse(a.as_bytes()).map(|r| (String::from_utf8(r.body).unwrap(), r.complete));
        assert_eq!(complete("HTTP/1.1 200 OK\r\nContent-Length: 4\r\n"), None, "no head yet");
        assert_eq!(complete("HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nab"), Some(("ab".into(), false)));
        assert_eq!(complete("HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nabcd"), Some(("abcd".into(), true)));
        assert_eq!(complete("HTTP/1.1 200 OK\r\n\r\nabcd"), Some(("abcd".into(), false)), "ends with the connection");
        let chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3;x=y\r\nabc\r\nA\r\n0123456789\r\n";
        assert_eq!(complete(chunked), Some(("abc0123456789".into(), false)));
        assert_eq!(complete(&format!("{chunked}0\r\n\r\n")), Some(("abc0123456789".into(), true)));
        assert_eq!(complete("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"), Some(("".into(), true)));
    }

    #[test]
    fn what_is_not_an_answer_is_none() {
        for a in ["", "\r\n\r\n", "SSH-2.0-OpenSSH_9.6\r\n\r\n", "HTTP/1.1\r\n\r\n", "HTTP/1.1 2\r\n\r\n", "HTTP/1.1 abc\r\n\r\n", "HTTP/2 200\r\n\r\n"] {
            assert_eq!(meaning(a), None, "{a:?}");
        }
    }

    /// Any number of interim answers is read in the same stack space.
    #[test]
    fn interim_answers_without_end_are_no_answer() {
        let flood = "HTTP/1.1 100 X\r\n\r\n".repeat(100_000);
        assert_eq!(meaning(&flood), None);
        assert_eq!(meaning(&format!("{flood}HTTP/1.1 200 OK\r\n\r\n")), taken(0, ""));
    }

    /// Whatever a peer sends, reading it ends and does not panic.
    #[test]
    fn no_answer_breaks_the_parser() {
        let pieces = [
            "HTTP/1.1 200 OK\r\n",
            "HTTP/1.1 100 X\r\n\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Content-Length: 18446744073709551615\r\n",
            "Content-Length: -1\r\n",
            "\r\n",
            "\r\n\r\n",
            "ffffffffffffffff\r\n",
            "fffffffffffffffe\r\nab",
            "5\r\nab",
            "0\r\n",
            "\"rejectedSpans\"",
            ":\"12",
            "\u{0}é",
            ";",
            "HTTP/1.1 é00",
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let mut s = String::new();
            for _ in 0..(x % 9) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                s.push_str(pieces[(x >> 32) as usize % pieces.len()]);
            }
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
            let _ = meaning(&s);
            let cut = (x >> 20) as usize % (s.len() + 1);
            let _ = parse(&s.as_bytes()[..cut]).map(Reply::meaning);
        }
    }
}

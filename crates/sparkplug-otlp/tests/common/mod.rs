//! A trace collector for tests: OTLP over HTTP on a port of its own, which answers as it is told,
//! and the rules of the protocol's messages, written from `trace.proto` and the specification of
//! its JSON encoding rather than from the exporter.
#![allow(dead_code)]
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

/// What the collector does with a request.
#[derive(Debug, Clone)]
pub enum Do {
    /// Reads it and sends these bytes.
    Answer(String),
    /// Reads it and sends these bytes one at a time.
    Drip(String),
    /// Sends these bytes without having read it, and keeps the connection open.
    Early(String),
    /// Reads it, keeps the connection open and never says anything.
    Hang,
    /// Does not even read it.
    Ignore,
    /// Reads it and closes the connection.
    Close,
}

pub fn answer(status: &str, fields: &str, body: &str) -> Do {
    Do::Answer(format!("HTTP/1.1 {status}\r\n{fields}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
}

pub fn ok() -> Do {
    answer("200 OK", "", "{}")
}

/// A request the collector read.
#[derive(Debug, Clone)]
pub struct Post {
    pub head: String,
    pub body: String,
    pub at: Instant,
}

pub struct Collector {
    pub address: String,
    posts: Arc<Mutex<Vec<Post>>>,
    connections: Arc<Mutex<Vec<TcpStream>>>,
    stop: Arc<AtomicBool>,
}

impl Collector {
    /// `react` says what to do with the nth connection, from 0.
    pub fn start(mut react: impl FnMut(usize) -> Do + Send + 'static) -> Collector {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let (posts, connections, stop) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(vec![])), Arc::new(AtomicBool::new(false)));
        let (p, c, s) = (posts.clone(), connections.clone(), stop.clone());
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                if s.load(Ordering::SeqCst) {
                    return;
                }
                let mut stream = stream.unwrap();
                let what = react(n);
                if !matches!(what, Do::Ignore | Do::Early(_)) {
                    let post = read_post(&mut stream);
                    p.lock().unwrap().push(post);
                }
                match what {
                    Do::Answer(bytes) => drop(stream.write_all(bytes.as_bytes())),
                    Do::Drip(bytes) => {
                        stream.set_nodelay(true).unwrap();
                        for b in bytes.bytes() {
                            if stream.write_all(&[b]).is_err() {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                    Do::Early(bytes) => {
                        let _ = stream.write_all(bytes.as_bytes());
                        c.lock().unwrap().push(stream);
                    }
                    Do::Close => {}
                    Do::Hang | Do::Ignore => c.lock().unwrap().push(stream),
                }
            }
        });
        Collector { address, posts, connections, stop }
    }

    pub fn posts(&self) -> Vec<Post> {
        self.posts.lock().unwrap().clone()
    }

    /// Connections left hanging.
    pub fn hanging(&self) -> usize {
        self.connections.lock().unwrap().len()
    }

    /// Every span received, after the payloads passed [`check_payload`].
    pub fn spans(&self) -> Vec<Value> {
        self.posts().iter().flat_map(|p| check_payload(&p.body)).collect()
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.connections.lock().unwrap().clear();
        let _ = TcpStream::connect(&self.address);
    }
}

fn read_post(s: &mut TcpStream) -> Post {
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let (mut bytes, mut buf) = (vec![], [0u8; 65536]);
    let end = loop {
        if let Some(i) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0, "the head ended early: {:?}", String::from_utf8_lossy(&bytes));
        bytes.extend_from_slice(&buf[..n]);
    };
    let head = String::from_utf8(bytes[..end].to_vec()).unwrap();
    let length = head.lines().find_map(|l| l.strip_prefix("Content-Length: ")).expect("a length").parse::<usize>().unwrap();
    while bytes.len() < end + length {
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0, "the body ended early");
        bytes.extend_from_slice(&buf[..n]);
    }
    assert_eq!(bytes.len(), end + length, "nothing after the body");
    Post { head, body: String::from_utf8(bytes[end..].to_vec()).unwrap(), at: Instant::now() }
}

/// An address nothing listens on, nor will: its port is one end of a connection that lasts as long as the
/// process. A port that was only free for a moment may be the next test's collector.
pub fn nobody() -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let s = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let address = s.local_addr().unwrap().to_string();
    std::mem::forget((l, s));
    address
}

/// An address that says nothing, not even that nobody is there, as behind a firewall: Linux lets a
/// connection wait whose listener has a full backlog.
pub fn silence() -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = l.local_addr().unwrap();
    let mut backlog = vec![];
    while let Ok(s) = TcpStream::connect_timeout(&address, Duration::from_millis(300)) {
        backlog.push(s);
        assert!(backlog.len() < 10_000, "the backlog has no end");
    }
    std::mem::forget((l, backlog));
    address.to_string()
}

pub fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let t = Instant::now();
    while !done() {
        assert!(t.elapsed() < Duration::from_secs(30), "waited 30 s for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The value of an attribute of a span, or `Null`.
pub fn attr(span: &Value, name: &str) -> Value {
    let v = span["attributes"].as_array().unwrap().iter().find(|a| a["key"] == format!("sparkplug.{name}")).map_or(&Value::Null, |a| &a["value"]);
    any_value(v)
}

fn any_value(v: &Value) -> Value {
    match v.as_object().and_then(|o| o.iter().next()) {
        None => Value::Null,
        Some((k, v)) if k == "intValue" => v.as_str().unwrap().parse::<i64>().unwrap().into(),
        Some((k, v)) if k == "arrayValue" => v["values"].as_array().unwrap().iter().map(any_value).collect(),
        Some((_, v)) => v.clone(),
    }
}

/// What a field of a message holds in OTLP's JSON.
#[derive(Clone, Copy)]
enum Is {
    /// `bytes` of this many bytes, not all zero: hex.
    Id(usize),
    Text,
    /// 64-bit integers: decimal strings.
    Fixed64,
    Int64,
    /// 32-bit integers, and enums up to this value: numbers.
    Uint(u64),
    Double,
    Bool,
    One(fn() -> Message),
    Many(fn() -> Message),
}
type Message = Vec<(&'static str, Is)>;

fn request() -> Message {
    vec![("resourceSpans", Is::Many(resource_spans))]
}
fn resource_spans() -> Message {
    vec![("resource", Is::One(resource)), ("scopeSpans", Is::Many(scope_spans)), ("schemaUrl", Is::Text)]
}
fn resource() -> Message {
    vec![("attributes", Is::Many(key_value)), ("droppedAttributesCount", Is::Uint(u32::MAX as u64))]
}
fn scope_spans() -> Message {
    vec![("scope", Is::One(scope)), ("spans", Is::Many(span)), ("schemaUrl", Is::Text)]
}
fn scope() -> Message {
    vec![("name", Is::Text), ("version", Is::Text), ("attributes", Is::Many(key_value)), ("droppedAttributesCount", Is::Uint(u32::MAX as u64))]
}
fn span() -> Message {
    let count = Is::Uint(u32::MAX as u64);
    vec![
        ("traceId", Is::Id(16)),
        ("spanId", Is::Id(8)),
        ("traceState", Is::Text),
        ("parentSpanId", Is::Id(8)),
        ("name", Is::Text),
        ("kind", Is::Uint(5)),
        ("startTimeUnixNano", Is::Fixed64),
        ("endTimeUnixNano", Is::Fixed64),
        ("attributes", Is::Many(key_value)),
        ("droppedAttributesCount", count),
        ("droppedEventsCount", count),
        ("droppedLinksCount", count),
        ("status", Is::One(status)),
        ("flags", count),
    ]
}
fn status() -> Message {
    vec![("message", Is::Text), ("code", Is::Uint(2))]
}
fn key_value() -> Message {
    vec![("key", Is::Text), ("value", Is::One(any))]
}
fn any() -> Message {
    vec![("stringValue", Is::Text), ("boolValue", Is::Bool), ("intValue", Is::Int64), ("doubleValue", Is::Double), ("arrayValue", Is::One(array))]
}
fn array() -> Message {
    vec![("values", Is::Many(any))]
}

fn check(at: &str, v: &Value, message: Message) {
    for (k, v) in v.as_object().unwrap_or_else(|| panic!("{at} is not an object: {v}")) {
        let (_, is) = *message.iter().find(|(name, _)| name == k).unwrap_or_else(|| panic!("{at} has no field {k:?}"));
        let at = format!("{at}.{k}");
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        let good = match is {
            Is::Id(n) => v.as_str().is_some_and(|s| s.len() == 2 * n && s.bytes().all(|b| b.is_ascii_hexdigit()) && s.bytes().any(|b| b != b'0')),
            Is::Text => v.is_string(),
            Is::Fixed64 => v.as_str().is_some_and(|s| digits(s) && s.parse::<u64>().is_ok()),
            Is::Int64 => v.as_str().is_some_and(|s| s.parse::<i64>().is_ok()),
            Is::Uint(max) => v.as_u64().is_some_and(|n| n <= max),
            // A number, or one of the three that JSON has none for.
            Is::Double => v.is_number() || ["NaN", "Infinity", "-Infinity"].iter().any(|s| v == s),
            Is::Bool => v.is_boolean(),
            Is::One(m) => {
                check(&at, v, m());
                true
            }
            Is::Many(m) => {
                v.as_array().unwrap_or_else(|| panic!("{at} is not an array")).iter().enumerate().for_each(|(i, v)| check(&format!("{at}[{i}]"), v, m()));
                true
            }
        };
        assert!(good, "{at}: {v}");
    }
}

/// Holds a payload to the protocol and returns its spans.
pub fn check_payload(body: &str) -> Vec<Value> {
    let v: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"));
    check("request", &v, request());
    let mut spans = vec![];
    for r in v["resourceSpans"].as_array().unwrap() {
        unique_keys(&r["resource"]);
        assert!(r["resource"]["attributes"].as_array().unwrap().iter().any(|a| a["key"] == "service.name"), "{r}");
        for s in r["scopeSpans"].as_array().unwrap() {
            spans.extend(s["spans"].as_array().unwrap().iter().cloned());
        }
    }
    assert!(!spans.is_empty(), "a request without spans");
    let time = |s: &Value, k: &str| s[k].as_str().unwrap().parse::<u64>().unwrap();
    let by_id: HashMap<(&str, &str), &Value> = spans.iter().map(|s| ((s["traceId"].as_str().unwrap(), s["spanId"].as_str().unwrap()), s)).collect();
    assert_eq!(by_id.len(), spans.len(), "span ids are unique");
    let mut roots = HashSet::new();
    for s in &spans {
        unique_keys(s);
        assert!(!s["name"].as_str().unwrap().is_empty());
        assert!(time(s, "startTimeUnixNano") <= time(s, "endTimeUnixNano"), "{s}");
        let trace = s["traceId"].as_str().unwrap();
        match s["parentSpanId"].as_str().and_then(|p| by_id.get(&(trace, p))) {
            Some(p) => {
                assert!(time(p, "startTimeUnixNano") <= time(s, "startTimeUnixNano") && time(s, "endTimeUnixNano") <= time(p, "endTimeUnixNano"), "{s} in {p}");
            }
            // The one span whose parent, if any, is the caller's.
            None => assert_eq!((&s["name"], s["kind"].as_u64()), (&Value::from("generate"), Some(2)), "{s}"),
        }
        if s["name"] == "generate" {
            assert!(roots.insert(attr(s, "request").as_i64().unwrap()), "one trace per request");
        }
    }
    spans
}

fn unique_keys(v: &Value) {
    let keys: Vec<_> = v["attributes"].as_array().unwrap().iter().map(|a| a["key"].as_str().unwrap()).collect();
    assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len(), "{keys:?}");
}

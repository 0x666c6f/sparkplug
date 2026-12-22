//! `serve --otlp-endpoint`: a trace of each request reaches a collector, the last one while the
//! server stops.
mod common;
#[path = "../../sparkplug-otlp/tests/common/mod.rs"]
mod otlp;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use common::*;
use otlp::{attr, nobody, ok, Collector};

/// One chat completion of `tokens` tokens; the status.
fn complete(addr: &str, tokens: u32, headers: &str) -> u16 {
    let body = format!(r#"{{"model":"nemochonk-nano","messages":[{{"role":"user","content":"hello"}}],"max_tokens":{tokens},"temperature":0}}"#);
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{headers}").unwrap();
    write!(s, "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut answer = String::new();
    s.read_to_string(&mut answer).unwrap();
    answer.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[test]
fn a_trace_of_each_request_reaches_the_collector() {
    let collector = Collector::start(|_| ok());
    let mut server = Server::start(&["--warmup", "--otlp-endpoint", &collector.address]);
    let (trace, span) = ("4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7");
    assert_eq!(complete(&server.addr, 5, &format!("traceparent: 00-{trace}-{span}-01\r\n")), 200);
    assert_eq!(complete(&server.addr, 5, &format!("traceparent: 00-{trace}-{span}-00\r\n")), 200, "a caller that does not sample");
    assert_eq!(complete(&server.addr, 7, ""), 200);
    server.signal(libc::SIGTERM);
    assert_eq!(server.wait(Duration::from_secs(30)), Some(0), "{:?}", server.log);

    // Neither the warm-up step nor the request whose caller does not sample is among them.
    let spans = collector.spans();
    let requests: Vec<_> = spans.iter().filter(|s| s["name"] == "generate").collect();
    assert_eq!(requests.iter().map(|s| attr(s, "completion_tokens")).collect::<Vec<_>>(), [5, 7]);
    assert_eq!((&requests[0]["traceId"], &requests[0]["parentSpanId"]), (&trace.into(), &span.into()));
    assert!(requests[1]["traceId"] != trace && requests[1].get("parentSpanId").is_none(), "{}", requests[1]);
    for request in requests {
        let of = |name: &str| spans.iter().filter(|s| s["traceId"] == request["traceId"] && s["name"] == name).count();
        assert!(of("prefill_chunk") + of("restore") >= 1 && of("decode") == 1 && of("decode_step") >= 1, "{spans:?}");
    }
    assert!(collector.posts()[0].body.contains("sparkplug.artifact_uuid"));
}

/// A server whose collector is not there serves, says so once, and stops as fast as always.
#[test]
fn a_missing_collector_is_a_warning() {
    let mut server = Server::start(&["--otlp-endpoint", &nobody()]);
    assert_eq!(complete(&server.addr, 5, ""), 200);
    assert!(server.line_with("sparkplug::otlp", Duration::from_secs(20)).is_some(), "{:?}", server.log);
    let failures = "sparkplug_trace_export_failures_total";
    assert!(metric(&server.get("/metrics").1, failures).unwrap() >= 1.0);
    server.signal(libc::SIGTERM);
    assert_eq!(server.wait(Duration::from_secs(30)), Some(0), "{:?}", server.log);
}

#[test]
fn an_address_that_cannot_work_is_a_usage_error() {
    let artifact = s(&fixture().artifact);
    for (args, why) in [
        (vec!["--otlp-endpoint", "https://collector:4318"], "plain HTTP only"),
        (vec!["--otlp-endpoint", "127.0.0.1:4318", "--no-telemetry"], "cannot be used with"),
    ] {
        let o = run(&[vec!["serve", artifact], args].concat());
        assert_eq!(code(&o), 2, "{}", stderr(&o));
        assert!(stderr(&o).contains(why), "{}", stderr(&o));
    }
}

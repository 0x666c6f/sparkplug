//! `sparkplug serve --dashboard` as a process: what the page and its routes say of a server that works, who gets nothing
//! from them, and that no viewer holds up a request or the end of the server. And a server without the flag, which has
//! none of it.
mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream, UdpSocket};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use common::{chat, code, exchange, http_get_with, http_post, long_answer, metric, run, s, status, stderr, stdout, Server};
use serde_json::{json, Value};
use sparkplug_core::state::KvPoolConfig;
use sparkplug_diag::part;

const SIGTERM: i32 = 15;
const PAGE: [&str; 4] = ["/dashboard", "/dashboard/app.js", "/dashboard/charts.js", "/dashboard/app.css"];
const DATA: [&str; 9] = [
    "/v1/telemetry/snapshot",
    "/v1/telemetry/history?res=1s",
    "/v1/telemetry/history?res=1m",
    "/v1/telemetry/bottlenecks",
    "/debug/requests",
    "/debug/requests/1",
    "/debug/memory",
    "/debug/config",
    "/debug/anomalies",
];
const STREAM: &str = "/v1/telemetry/stream";
const STUCK: Duration = Duration::from_secs(60);

fn json_of(srv: &Server, path: &str) -> Value {
    let (status, body) = srv.get(path);
    assert_eq!(status, 200, "{path}: {body}");
    serde_json::from_str(&body).unwrap_or_else(|e| panic!("{path}: {e}: {body}"))
}

/// The names of the server's threads.
fn threads(srv: &Server) -> Vec<String> {
    let tasks = std::fs::read_dir(format!("/proc/{}/task", srv.child.id())).unwrap();
    tasks.filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("comm")).ok()).map(|name| name.trim_end().into()).collect()
}

/// Waits until something holds.
fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let since = Instant::now();
    while !holds() {
        assert!(since.elapsed() < STUCK, "never: {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The body of an answer, whatever bytes it has.
fn bytes_of(srv: &Server, path: &str) -> Vec<u8> {
    let mut s = TcpStream::connect(&srv.addr).unwrap();
    s.set_read_timeout(Some(STUCK)).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", srv.addr).unwrap();
    let mut raw = vec![];
    s.read_to_end(&mut raw).unwrap();
    assert!(raw.starts_with(b"HTTP/1.1 200 "), "{path}: {}", String::from_utf8_lossy(&raw[..raw.len().min(400)]));
    let body = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    raw.split_off(body)
}

/// Asks for something and reads no more than the beginning of it.
fn begun(srv: &Server, path: &str, mut s: TcpStream) -> TcpStream {
    // What never comes is an error, and not a test that hangs.
    s.set_read_timeout(Some(STUCK)).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: {}\r\n\r\n", srv.addr).unwrap();
    let mut head = [0; 12];
    s.read_exact(&mut head).unwrap();
    assert_eq!(&head, b"HTTP/1.1 200", "{path}");
    s
}

/// A viewer that reads when the test does.
fn viewer(srv: &Server, path: &str) -> TcpStream {
    begun(srv, path, TcpStream::connect(&srv.addr).unwrap())
}

/// One that reads nothing, and for whom the server has to wait: over the loopback the system itself takes more than a megabyte for a
/// client, but it goes by the size of the segments, and with small ones that is some 50 KB.
fn stuck(srv: &Server, path: &str) -> TcpStream {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_recv_buffer_size(4 << 10).unwrap();
    let bytes: libc::c_int = 536;
    // SAFETY: the option is an int, and `bytes` outlives the call.
    let set = unsafe {
        let len = std::mem::size_of_val(&bytes) as libc::socklen_t;
        libc::setsockopt(socket.as_raw_fd(), libc::IPPROTO_TCP, libc::TCP_MAXSEG, std::ptr::from_ref(&bytes).cast(), len)
    };
    assert_eq!(set, 0, "{}", std::io::Error::last_os_error());
    let rt = tokio::runtime::Builder::new_current_thread().enable_io().build().unwrap();
    let s = rt.block_on(socket.connect(srv.addr.parse().unwrap())).unwrap().into_std().unwrap();
    s.set_nonblocking(false).unwrap();
    begun(srv, path, s)
}

/// `serve` is off by default in every sense: a route, a thread or a series of the page would show here. With the flag all of
/// them are there, so none is looked for under a wrong name.
#[test]
fn there_is_no_page_without_the_flag() {
    let series = ["sparkplug_dashboard_viewers", "sparkplug_anomaly_active", "sparkplug_memory_bytes", "process_resident_memory_bytes"];
    let paths = || PAGE.into_iter().chain(DATA).chain(["/dashboard/", STREAM, "/v1/telemetry/experts", "/debug/bundle", "/readyz"]);
    let plain = Server::start(&[]);
    let nowhere = plain.get("/no/such/path");
    assert_eq!(nowhere.0, 404);
    // Time for a thread that would begin late.
    std::thread::sleep(Duration::from_secs(1));
    for path in paths() {
        assert_eq!(plain.get(path), nowhere, "{path}");
    }
    let page = plain.get("/metrics").1;
    assert!(series.iter().all(|name| !page.contains(name)), "{page}");
    let without = threads(&plain);
    assert!(!without.iter().any(|name| name == "sparkplug-live"), "{without:?}");

    let mut with = Server::start(&["--dashboard"]);
    assert!(with.line_with("dashboard at http://", STUCK).is_some_and(|line| line.ends_with("/dashboard, for this machine")), "{:?}", with.log);
    for path in paths().filter(|path| ![STREAM, "/v1/telemetry/experts", "/debug/requests/1", "/dashboard/"].contains(path)) {
        assert!(bytes_of(&with, path).len() > 20, "{path}");
    }
    until("the series of the page", || {
        let page = with.get("/metrics").1;
        series.iter().all(|name| page.contains(name))
    });
    let threads = threads(&with);
    assert_eq!(threads.iter().filter(|name| *name == "sparkplug-live").count(), 1, "{threads:?}");
}

/// The numbers are those of the server's own work, and the way from the engine to the page loses nothing of them.
#[test]
fn the_page_shows_what_the_server_does() {
    let srv = Server::start(&["--dashboard", "--max-concurrency", "4"]);
    let mut watching = BufReader::new(viewer(&srv, &format!("{STREAM}?hz=4")));
    let answers: Vec<_> = (0..3)
        .map(|i| {
            let addr = srv.addr.clone();
            std::thread::spawn(move || http_post(&addr, "/v1/chat/completions", &long_answer(60 + i, i == 0)))
        })
        .collect();
    assert!(answers.into_iter().all(|a| a.join().unwrap().0 == 200));
    // The stream tells of each of them when it has ended. They may all be over before the first frame is due.
    let (mut done, mut frames, mut line) = (vec![], 0, String::new());
    while done.len() < 3 || frames == 0 {
        line.clear();
        assert!(watching.read_line(&mut line).unwrap() > 0, "the stream ended");
        frames += usize::from(line == "event: frame\n");
        if line == "event: done\n" {
            line.clear();
            watching.read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(line.strip_prefix("data: ").unwrap()).unwrap();
            done.push(request["output_tokens"].as_u64().unwrap());
        }
    }
    done.sort();
    assert_eq!(done, [60, 61, 62]);

    let snapshot = json_of(&srv, "/v1/telemetry/snapshot");
    assert_eq!((&snapshot["schema"], snapshot["recent"].as_array().unwrap().len()), (&json!(1), 3));
    assert_eq!((&snapshot["engine"]["slots"], &snapshot["engine"]["max_context"]), (&json!(4), &json!(1024)));
    assert!(snapshot["engine"]["moe"]["top_k"].as_u64().unwrap() > 0, "{}", snapshot["engine"]);
    // Nobody has compared the checksums: that is what --verify-payload is for.
    assert_eq!(snapshot["weights"]["integrity"]["matched_at_start"], 0);
    let version = stdout(&run(&["--version"]));
    let commit = snapshot["build"]["git_sha"].as_str().unwrap();
    assert!(!commit.is_empty() && version.contains(commit), "{commit} is not in {version}");
    let request = &json_of(&srv, "/debug/requests")["recent"][0];
    let detail = json_of(&srv, &format!("/debug/requests/{}", request["id"]));
    assert!(detail["spans"].as_array().unwrap().len() > 3, "{detail}");
    let config = json_of(&srv, "/debug/config");
    assert_eq!((&config["engine"]["max_concurrency"], &config["server"]["api_key"]), (&json!(4), &Value::Null));
    assert_eq!(json_of(&srv, "/readyz")["ready"], true);
    assert_eq!(srv.get("/v1/telemetry/experts").0, 404);
    let rows = json_of(&srv, "/debug/memory");
    assert!(rows.to_string().contains("\"kv\""), "{rows}");

    // With the checksums compared, the page says so.
    let checked = Server::start(&["--dashboard", "--verify-payload"]);
    let weights = &json_of(&checked, "/v1/telemetry/snapshot")["weights"];
    assert!(weights["tensors"].as_u64().unwrap() > 0 && weights["integrity"]["matched_at_start"] == weights["tensors"], "{weights}");
}

/// Whoever asks a running server how it is set hears of every flag that `serve --help` has, whichever way it was given. Of what may
/// be a key, a path, an address or a name it only says that there is one. The bundle has the same.
#[test]
fn the_settings_have_every_flag_of_serve_and_nothing_private() {
    const PRIVATE: &str = "quokka-4711";
    let dir = tempfile::tempdir().unwrap();
    let own = dir.path().join(PRIVATE);
    std::fs::create_dir(&own).unwrap();
    let (file, trace, cache) = (own.join("sparkplug.toml"), own.join("trace.jsonl"), own.join("cache"));
    std::fs::write(&file, "[serve]\nvision_max_pixels = 784\ndefault_min_p = 0.25\n").unwrap();
    let collector = format!("http://127.0.0.1:9/{PRIVATE}");
    let srv = Server::start(&[
        "--dashboard",
        "--config",
        s(&file),
        "--trace-out",
        s(&trace),
        "--ssd-cache",
        s(&cache),
        "--ssd-cache-budget",
        "1GiB",
        "--otlp-endpoint",
        &collector,
        "--served-model-name",
        "nemochonk-nano",
        PRIVATE,
    ]);
    let (status, text) = srv.get("/debug/config");
    assert_eq!(status, 200, "{text}");
    let config: Value = serde_json::from_str(&text).unwrap();
    let help = stdout(&run(&["serve", "--help"]));
    let flags: Vec<String> = help.lines().filter_map(|l| Some(l.strip_prefix("      --")?.split([' ', '[']).next()?.replace('-', "_"))).collect();
    assert!(flags.len() > 60 && flags.iter().any(|flag| flag == "vision_cache_budget"), "{flags:?}");
    let missing: Vec<&String> = flags.iter().filter(|flag| config["flags"].get(flag.as_str()).is_none()).collect();
    assert!(missing.is_empty(), "/debug/config does not name {missing:?}");
    for (flag, value) in [
        ("max_context", json!(1024)),
        ("vision", json!(false)),
        ("vision_max_pixels", json!(784)),
        ("vision_cache_budget", json!(256 << 20)),
        ("default_min_p", json!(0.25)),
        ("ssd_cache_budget", json!(1 << 30)),
        ("stream_granularity", json!("step")),
        ("api_key", json!(null)),
        ("ssd_cache", json!("set")),
        ("trace_out", json!("set")),
        ("otlp_endpoint", json!("set")),
        ("served_model_name", json!(["set", "set"])),
        ("artifact", json!("set")),
        ("config", json!("set")),
    ] {
        assert_eq!(config["flags"][flag], value, "{flag}");
    }
    assert!(!text.contains(PRIVATE) && !text.contains(s(dir.path())), "{text}");
    let bundle = sparkplug_diag::read(&bytes_of(&srv, "/debug/bundle")[..]).unwrap();
    assert_eq!(String::from_utf8_lossy(bundle.part(part::CONFIG).unwrap()), text);
}

/// An address of this machine that is not its loopback, if it has a network.
fn own_address() -> Option<IpAddr> {
    // Of a datagram socket this sends nothing: the system only picks the address that it would send from.
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    socket.local_addr().ok().map(|addr| addr.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
}

#[test]
fn whoever_may_not_see_it_is_refused() {
    let refused = |addr: &str, path: &str, headers: &str| {
        let (status, body) = http_get_with(addr, path, headers);
        (status, serde_json::from_str::<Value>(&body).map_or(Value::Null, |v| v["error"]["code"].clone()))
    };
    let open = Server::start(&["--dashboard", "--host", "0.0.0.0"]);
    let port = open.addr.rsplit(':').next().unwrap();
    let here = format!("127.0.0.1:{port}");
    for path in PAGE.into_iter().chain([DATA[0], "/debug/bundle"]) {
        // It answers: with a page of text, or with the bytes of a bundle.
        assert!(!bytes_of(&open, path).is_empty(), "{path}");
        assert_eq!(refused(&here, path, "X-Forwarded-For: 192.168.1.20\r\n"), (403, json!("other_machine")), "{path}");
        assert_eq!(refused(&here, path, "Origin: https://example.com\r\n"), (403, json!("cross_site_request")), "{path}");
        assert_eq!(refused(&here, path, "Sec-Fetch-Site: cross-site\r\n"), (403, json!("cross_site_request")), "{path}");
        // What a browser sends to a name that somebody has pointed at this machine.
        let rebound = exchange(&here, &format!("GET {path} HTTP/1.1\r\nHost: example.com:{port}\r\nConnection: close\r\n\r\n")).unwrap();
        assert!(status(&rebound) == 403 && rebound.contains("host_not_allowed"), "{path}: {rebound}");
    }
    // By its own address in the network, this machine is as any other one there.
    if let Some(ip) = own_address() {
        let there = std::net::SocketAddr::new(ip, port.parse().unwrap()).to_string();
        assert_eq!(refused(&there, DATA[0], ""), (403, json!("other_machine")));
        assert_eq!(http_get_with(&there, "/healthz", "").0, 200, "the API is where --host says");
        let mut invited = Server::start(&["--dashboard", "--host", "0.0.0.0", "--dashboard-allow-other-machines"]);
        let there = std::net::SocketAddr::new(ip, invited.addr.rsplit(':').next().unwrap().parse().unwrap()).to_string();
        assert_eq!(http_get_with(&there, DATA[0], "").0, 200);
        assert!(invited.line_with("dashboard at http://", STUCK).is_some_and(|line| line.ends_with("for any machine")));
        assert!(invited.log.iter().any(|line| line.contains("--dashboard-allow-other-machines without --api-key")), "{:?}", invited.log);
    }
    let locked = Server::start(&["--dashboard", "--api-key", "s3cret-of-this-test"]);
    for path in DATA.into_iter().chain([STREAM, "/debug/bundle"]) {
        assert_eq!(refused(&locked.addr, path, ""), (401, json!("invalid_api_key")), "{path}");
        assert_eq!(refused(&locked.addr, path, "Authorization: Bearer s3cre\r\n"), (401, json!("invalid_api_key")), "{path}");
    }
    let key = "Authorization: Bearer s3cret-of-this-test\r\n";
    assert_eq!(http_get_with(&locked.addr, DATA[0], key).0, 200);
    let config = http_get_with(&locked.addr, "/debug/config", key).1;
    assert!(config.contains("\"api_key\":\"set\"") && !config.contains("s3cret"), "{config}");
}

#[test]
fn the_permission_for_others_needs_a_page() {
    for command in ["serve", "doctor"] {
        let o = run(&[command, "m.splug", "--dashboard-allow-other-machines"]);
        assert!(code(&o) == 2 && stderr(&o).contains("--dashboard-allow-other-machines"), "{command}: {} {}", code(&o), stderr(&o));
    }
}

/// A prompt, its answer and the tokens of both are the clients' own. None of them is on any page, in the stream or in the bundle.
#[test]
fn no_text_and_no_token_leaves_through_the_page() {
    const SECRET: &str = "quokka zebra 4711 marzipan";
    let srv = Server::start(&["--dashboard"]);
    let mut watching = viewer(&srv, STREAM);
    let tokens: Value = serde_json::from_str(&http_post(&srv.addr, "/tokenize", &json!({"model": "nemochonk-nano", "prompt": SECRET}).to_string()).1).unwrap();
    let ids: Vec<String> = tokens["tokens"].as_array().unwrap_or_else(|| panic!("{tokens}")).iter().map(Value::to_string).collect();
    assert!(ids.len() > 8, "{tokens}");
    let ask = json!({"model": "nemochonk-nano", "max_tokens": 40, "temperature": 0, "logit_bias": {common::byte_token(b'q').to_string(): 100},
                     "user": "somebody-in-particular", "messages": [{"role": "user", "content": SECRET}]});
    let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &ask.to_string());
    assert!(status == 200 && answer.contains(&"q".repeat(40)), "{answer}");
    until("the request on the page", || !json_of(&srv, "/debug/requests")["recent"].as_array().unwrap().is_empty());

    let id = json_of(&srv, "/debug/requests")["recent"][0]["id"].to_string();
    let mut said: Vec<(String, String)> = DATA
        .iter()
        .map(|path| path.to_string())
        .chain([format!("/debug/requests/{id}"), "/metrics".into(), "/readyz".into()])
        .map(|path| (path.clone(), srv.get(&path).1))
        .collect();
    let bundle = sparkplug_diag::read(&bytes_of(&srv, "/debug/bundle")[..]).unwrap();
    said.extend(bundle.parts().map(|(path, bytes)| (format!("bundle {path}"), String::from_utf8_lossy(bytes).into_owned())));
    srv.signal(SIGTERM);
    let mut stream = vec![];
    watching.read_to_end(&mut stream).unwrap();
    said.push((STREAM.into(), String::from_utf8_lossy(&stream).into_owned()));
    assert!(said.iter().map(|(_, text)| text.len()).sum::<usize>() > 100_000);
    let (run_of_ids, dir) = (ids[1..5].join(","), common::fixture().dir.path().to_str().unwrap().to_owned());
    let spaced = ids[1..5].join(", ");
    for (path, text) in said {
        for private in ["quokka", "marzipan", "qqqq", "somebody-in-particular", &run_of_ids, &spaced, &dir] {
            assert!(!text.contains(private), "{path} has {private:?}");
        }
    }
}

/// `sparkplug doctor --bundle` had nothing to read: no command wrote one.
#[test]
fn the_bundle_of_the_page_is_one_that_the_doctor_reads() {
    const KEY: &str = "s3cret-of-this-test";
    let srv = Server::start(&["--dashboard", "--api-key", KEY]);
    let authorized = format!("GET /debug/bundle HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {KEY}\r\nConnection: close\r\n\r\n", srv.addr);
    let mut asked = TcpStream::connect(&srv.addr).unwrap();
    asked.set_read_timeout(Some(STUCK)).unwrap();
    asked.write_all(authorized.as_bytes()).unwrap();
    let mut raw = vec![];
    asked.read_to_end(&mut raw).unwrap();
    let head = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let bytes = raw.split_off(head);
    let head = String::from_utf8(raw).unwrap();
    assert!(head.starts_with("HTTP/1.1 200 ") && head.contains("filename=\"sparkplug-bundle-"), "{head}");
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bundle.tar.gz");
    std::fs::write(&file, &bytes).unwrap();

    let o = run(&["doctor", "--bundle", s(&file), "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let report: Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!((&report["state"], &report["active"]), (&json!("ready"), &json!(0)), "{report}");
    assert!(report["serves"].as_str().is_some_and(|what| what.contains("reference")), "{report}");
    let findings = report["findings"].as_array().unwrap();
    assert!(findings.iter().all(|f| f["kind"] != "unreadable"), "{report}");

    let bundle = sparkplug_diag::read(&bytes[..]).unwrap();
    for path in [part::METRICS, part::SNAPSHOT, part::HISTORY, part::CONFIG, part::TRACE, part::MEMINFO] {
        assert!(bundle.part(path).is_some_and(|bytes| !bytes.is_empty()), "{path} is missing");
    }
    assert!(!bundle.parts().any(|(_, bytes)| String::from_utf8_lossy(bytes).contains(KEY)));
}

/// Eight viewers that read nothing, and as many answers as may be on the way that nobody reads either: a request beside them is
/// answered as ever, and the server ends when it is told to, though nothing limits how long a client may be silent.
#[test]
fn viewers_that_do_not_read_hold_up_neither_a_request_nor_the_end() {
    // Another program may keep the machine busy for a second. It does not do so every time.
    let ended_in: Vec<Duration> = (0..3)
        .map(|_| {
            let mut srv = Server::start(&["--dashboard", "--client-timeout", "0"]);
            let alone = http_post(&srv.addr, "/v1/chat/completions", &long_answer(200, false));
            let mut viewers: Vec<TcpStream> = (0..8).map(|_| stuck(&srv, STREAM)).collect();
            assert_eq!(srv.get(STREAM).0, 503, "there are eight places");
            viewers.extend((0..31).map(|_| stuck(&srv, DATA[0])));
            let beside = http_post(&srv.addr, "/v1/chat/completions", &long_answer(200, false));
            let text = |(status, body): &(u16, String)| {
                assert_eq!(*status, 200, "{body}");
                serde_json::from_str::<Value>(body).unwrap()["choices"][0]["message"].clone()
            };
            assert_eq!(text(&beside), text(&alone));
            // One that does read hears that it is over, and its answer is whole.
            drop(viewers.pop());
            drop(viewers.remove(0));
            let mut reader = None;
            until("a place for one that reads", || {
                let mut s = TcpStream::connect(&srv.addr).unwrap();
                s.set_read_timeout(Some(STUCK)).unwrap();
                write!(s, "GET {STREAM} HTTP/1.1\r\nHost: {}\r\n\r\n", srv.addr).unwrap();
                let mut head = [0; 12];
                s.read_exact(&mut head).unwrap();
                reader = (&head == b"HTTP/1.1 200").then_some(s);
                reader.is_some()
            });
            let mut reader = reader.unwrap();
            let reading = std::thread::spawn(move || {
                let mut all = String::new();
                reader.read_to_string(&mut all).map(|_| all)
            });
            let since = Instant::now();
            srv.signal(SIGTERM);
            assert_eq!(srv.wait(STUCK), Some(0), "{:?}", srv.log);
            let took = since.elapsed();
            let all = reading.join().unwrap().expect("a whole answer");
            assert!(
                all.contains("event: bye\ndata: {\"reason\":\"stopped\"}\n\n") || all.contains("event: bye\ndata: {\"reason\":\"draining\"}\n\n"),
                "no goodbye"
            );
            assert!(all.ends_with("0\r\n\r\n"), "{:?}", &all[all.len() - 40..]);
            // The server did wait for the others: the last one, who asked for a snapshot, has a part of it.
            let mut part = vec![];
            let _ = viewers.pop().unwrap().read_to_end(&mut part);
            let part = String::from_utf8_lossy(&part);
            let length = part.lines().find_map(|line| line.strip_prefix("content-length: ")).expect("a length").parse::<usize>().unwrap();
            assert!(part.len() < length, "{} of {length} bytes: nobody was stuck", part.len());
            took
        })
        .collect();
    // The wait for other connections that do not end is 2 s.
    assert!(ended_in.iter().min().unwrap() < &Duration::from_millis(1_500), "{ended_in:?}");
}

/// `--kv-pool` (ADR-017): the page has the pages of the pool as `/metrics` has them. What two conversations have in
/// common counts once, and what is kept without a request is the pool's and no slot's.
#[test]
fn the_page_shows_the_pool_that_the_slots_share() {
    let srv = Server::start(&["--dashboard", "--max-concurrency", "2", "--kv-pool", "2048"]);
    let common = "A tiny model reads the text and writes it back. ".repeat(17);
    let prompts = ["One.", "Another one."].map(|end| chat(&srv, &format!("{common}{end}")).1);
    assert!(prompts.iter().all(|&n| n > 256), "{prompts:?}: a page in common");
    let shown = |name: &str| format!("sparkplug_kv_pool_pages{name}");
    let of = |snapshot: &Value, name: &str| snapshot["series"][shown(name)].as_f64().map(|n| n as u64);
    // The frame can already be idle while the last /metrics sample still shows the second prompt being restored.
    // The engine counts generated tokens after releasing the slot, in the same stats as the pool gauges.
    let page = srv.get("/metrics").1;
    let generated = metric(&page, "sparkplug_generation_tokens_total").unwrap();
    let mut snapshot = Value::Null;
    until("the page has read /metrics since the last answer", || {
        snapshot = json_of(&srv, "/v1/telemetry/snapshot");
        snapshot["series"]["sparkplug_generation_tokens_total"].as_f64() == Some(generated)
            && snapshot["series"]["sparkplug_active_requests"].as_f64() == Some(0.0)
            && of(&snapshot, "_shared") > Some(0)
            && snapshot["frame"]["load"]["active"] == 0
    });
    for name in ["", "_free", "_used", "_shared", "_idle"] {
        assert_eq!(of(&snapshot, name).map(|n| n as f64), metric(&page, &shown(name)), "{name}");
    }
    let used = of(&snapshot, "_used").unwrap();
    assert_eq!((of(&snapshot, ""), of(&snapshot, "_free"), of(&snapshot, "_idle")), (Some(8), Some(8 - used), Some(used)));

    let engine = &snapshot["engine"];
    let bytes = |name: &str| engine[name].as_u64().unwrap();
    let kv = |memory: &Value| memory["rows"].as_array().unwrap().iter().find(|row| row["id"] == "kv").unwrap().clone();
    let row = kv(&snapshot["frame"]["memory"]);
    let (a_page, tables) = (256 * bytes("kv_bytes_per_token"), KvPoolConfig::table_bytes(2, 1024));
    assert_eq!((row["used_bytes"].as_u64(), row["reserved_bytes"].as_u64()), (Some(used * a_page), Some(8 * a_page + tables)));
    let planned = metric(&page, "sparkplug_memory_plan_bytes{part=\"slots\"}").unwrap() as u64;
    assert_eq!(row["reserved_bytes"].as_u64(), Some(planned - 2 * bytes("ring_bytes_per_slot")), "as the plan of the start has it");
    let slots = snapshot["frame"]["memory"]["slots"].as_array().unwrap();
    assert!(slots.len() == 2 && slots.iter().all(|slot| slot["kv_bytes"] == 0 && slot["request"].is_null()), "{slots:?}");

    let ledger = json_of(&srv, "/debug/memory");
    assert_eq!(kv(&ledger["memory"])["used_bytes"], row["used_bytes"]);
    assert_eq!(ledger["one_more_slot_bytes"].as_u64(), Some(bytes("ring_bytes_per_slot") + KvPoolConfig::table_bytes(3, 1024) - tables));
    let cfg = json_of(&srv, "/debug/config");
    assert_eq!(cfg["engine"]["kv_pool"], 2048);
    assert_eq!(cfg["engine"]["kv_grow_ready_only"], false);
}

#[test]
fn kv_grow_ready_only_follows_the_flag_and_the_environment() {
    let check = |env: Option<&str>, extra: &[&str]| {
        let mut c = common::bin();
        c.args(["serve", s(&common::fixture().artifact), "--port", "0", "--max-context", "1024", "--checkpoint-budget", "64MiB", "--dashboard"]);
        c.args(["--kv-pool", "2048"]).args(extra).env("SPARKPLUG_LOG_LEVEL", "info");
        if let Some(value) = env {
            c.env("SPARKPLUG_KV_GROW_READY_ONLY", value);
        }
        let srv = Server::try_start(c).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
        let cfg = json_of(&srv, "/debug/config");
        (cfg["engine"]["kv_grow_ready_only"].as_bool(), cfg["flags"]["kv_grow_ready_only"].as_bool())
    };
    assert_eq!(check(None, &[]), (Some(false), Some(false)));
    assert_eq!(check(Some("1"), &[]), (Some(true), Some(true)));
    assert_eq!(check(Some("0"), &[]), (Some(false), Some(false)));
    assert_eq!(check(Some("0"), &["--kv-grow-ready-only"]), (Some(true), Some(true)));
}

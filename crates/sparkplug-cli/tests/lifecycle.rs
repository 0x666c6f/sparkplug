//! `sparkplug serve` as a process at `--max-concurrency 8` (ROADMAP M3 items 8 and 9): the
//! start-up timeline it logs and exports, the drain on the first signal, the exit on the second, an
//! engine that fails or hangs, clients that go away or never finish what they began, and what the
//! prefix cache keeps beyond the slots: `--ram-tier` when a slot is reused, `--ssd-cache` over a restart.
mod common;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

use common::{
    chat, chat_with, code, dense_fixture, exchange, faulty_artifact, fixture, http_post, long_answer, metric, request, revision, run, s, says_close, spoil,
    status, stderr, Running, Server, HANGS,
};
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sparkplug_core::cpu_affinity::{allowed, CpuSet, Topology, SYSFS};

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;
const C8: [&str; 2] = ["--max-concurrency", "8"];

/// A request the client never finishes: the headers without the blank line that ends them. The server has read them when
/// this returns.
fn half_sent_request(addr: &str) -> TcpStream {
    let mut c = TcpStream::connect(addr).unwrap();
    c.write_all(b"GET /healthz HTTP/1.1\r\nHost: x\r\n").unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while !is_read(&c) {
        assert!(Instant::now() < deadline, "the server does not read it");
        std::thread::sleep(Duration::from_millis(1));
    }
    c
}

/// Whether the server has read all that `client` has sent, as the system has it in its books.
fn is_read(client: &TcpStream) -> bool {
    let mut on_its_way: libc::c_int = 0;
    // SAFETY: the socket is open, and `on_its_way` outlives the call that writes it.
    assert_eq!(unsafe { libc::ioctl(client.as_raw_fd(), libc::TIOCOUTQ, &mut on_its_way) }, 0);
    let name = |end: SocketAddr| match end {
        SocketAddr::V4(end) => format!("{:08X}:{:04X}", u32::from_ne_bytes(end.ip().octets()), end.port()),
        SocketAddr::V6(end) => panic!("{end}"),
    };
    let (server, client) = (name(client.peer_addr().unwrap()), name(client.local_addr().unwrap()));
    // A line for each socket: its number, its own address, the other one, its state, and `sent:received` that waits.
    let sockets = std::fs::read_to_string("/proc/net/tcp").unwrap();
    let mut lines = sockets.lines().map(|l| l.split_whitespace().collect::<Vec<_>>());
    let of_the_server = lines.find(|l| l[1] == server && l[2] == client);
    on_its_way == 0 && of_the_server.is_some_and(|l| l[4].ends_with(":00000000"))
}

/// `serve` with room for long answers.
fn with_room(artifact: &Path, extra: &[&str]) -> Server {
    let mut command = common::bin();
    command.args(["serve", s(artifact), "--port", "0", "--checkpoint-budget", "64MiB", "--max-context", "4096"]).args(extra);
    command.env("SPARKPLUG_LOG_LEVEL", "info");
    Server::try_start(command).unwrap_or_else(|e| panic!("{e:?}"))
}

/// Waits until `n` requests are in the engine, or one of them is over already.
fn until_active(srv: &Server, n: u32) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while metric(&srv.get("/metrics").1, "sparkplug_active_requests") != Some(f64::from(n)) && !srv.is_over() {
        assert!(Instant::now() < deadline, "{n} requests were never seen to run");
    }
}

/// Tells the server to stop, and waits until it drains, which is a moment after it has said so.
fn drain(srv: &mut Server) {
    srv.signal(SIGTERM);
    assert!(srv.line_with("draining (up to 30 s", Duration::from_secs(60)).is_some(), "{}", srv.log.join("\n"));
    let deadline = Instant::now() + Duration::from_secs(60);
    while srv.try_get("/healthz").is_ok_and(|(status, _)| status == 200) {
        assert!(Instant::now() < deadline, "the drain never began");
    }
}

#[test]
fn serve_logs_its_start_stage_by_stage_and_exports_it() {
    let mut srv = Server::start(&C8);
    // One line per line of the budget of WEIGHT_FORMAT.md §7.5, then the tier, the plan, and ready.
    for stage in ["verify", "context", "map+register", "state", "tokenizer", "graph", "warmup"] {
        assert!(srv.log.iter().any(|l| l.contains(&format!("startup {stage} ")) && l.contains(" s of ")), "no line for {stage} in\n{}", srv.log.join("\n"));
    }
    let log = srv.log.join("\n");
    assert!(log.contains("residency host (the reference backend reads the mapping)"), "{log}");
    assert!(log.contains("memory plan: weights ") && log.contains("state 8 slots × 1024 tokens"), "{log}");
    assert!(log.contains(" s of 3.00 s (backend reference (CPU FP32), residency host)"), "{log}");
    assert!(!log.contains('\u{1b}'), "no colour codes off a terminal");
    let ready = log.find("ready in ").unwrap();
    assert!(ready < log.find("listening on ").unwrap(), "ready is logged before the socket is announced");

    let (status, health) = srv.get("/healthz");
    assert_eq!(status, 200);
    assert!(health.contains("\"status\":\"ready\"") && health.contains("\"max_concurrency\":8"), "{health}");
    let (status, metrics) = srv.get("/metrics");
    assert_eq!(status, 200);
    let revision = revision();
    assert!(metrics.contains(&format!("git_sha=\"{revision}\"")), "/metrics names another revision than {revision}");
    let stage =
        |name: &str| metric(&metrics, &format!("sparkplug_cold_start_seconds{{stage=\"{name}\"}}")).unwrap_or_else(|| panic!("no stage {name} in\n{metrics}"));
    let total = stage("total");
    assert!(total > 0.0 && total < 60.0, "{total}");
    for name in ["verify", "context", "map", "register", "state", "tokenizer", "graph", "warmup"] {
        assert!((0.0..=total).contains(&stage(name)), "{name}: {} of {total}", stage(name));
    }
    assert!(stage("state") > 0.0 && stage("tokenizer") > 0.0);
    // The whole payload is read from the page cache by the CPU oracle.
    let weights = metric(&metrics, "sparkplug_weights_bytes{residency=\"host\"}").expect("the weights series");
    assert!(weights > 0.0 && weights <= std::fs::metadata(&fixture().artifact).unwrap().len() as f64);
    // What the server's memory is to be held against, later on.
    let planned = |part: &str| metric(&metrics, &format!("sparkplug_memory_plan_bytes{{part=\"{part}\"}}")).unwrap_or_else(|| panic!("no {part}"));
    assert_eq!(planned("weights"), weights);
    assert!(planned("slots") > 0.0 && planned("checkpoints") >= (64 << 20) as f64 && planned("scratch") > 0.0, "{metrics}");
    assert_eq!((planned("ram_tier"), planned("ssd_cache")), (0.0, 0.0), "{metrics}");
    for own in ["committed", "anonymous", "file"] {
        let series = format!("sparkplug_process_memory_bytes{{kind=\"{own}\"}}");
        assert!(metric(&metrics, &series).is_some_and(|bytes| bytes > 0.0), "no {series} in\n{metrics}");
    }
    // The 2 MiB-page gauge is read off the start-up path and arrives a moment later.
    let deadline = Instant::now() + Duration::from_secs(10);
    while metric(&srv.get("/metrics").1, "sparkplug_weights_pmd_mapped_bytes").is_none() {
        assert!(Instant::now() < deadline, "sparkplug_weights_pmd_mapped_bytes never appeared");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(srv.line_with("mapped with 2 MiB entries (FilePmdMapped)", Duration::from_secs(10)).is_some());
}

#[test]
fn the_first_signal_drains_and_the_server_exits_0() {
    for signal in [SIGTERM, SIGINT] {
        let mut srv = Server::start(&C8);
        assert_eq!(srv.get("/healthz").0, 200);
        let t = Instant::now();
        srv.signal(signal);
        assert_eq!(srv.wait(Duration::from_secs(20)), Some(0), "signal {signal}:\n{}", srv.log.join("\n"));
        assert!(t.elapsed() < Duration::from_secs(10), "nothing was active: the drain is immediate ({:?})", t.elapsed());
        let log = srv.log.join("\n");
        let (draining, stopped) = (log.find("draining (up to 30 s; a second signal exits at once)"), log.find("\nstopped"));
        assert!(draining.is_some() && stopped.is_some() && draining < stopped, "{log}");
        assert!(TcpStream::connect(&srv.addr).is_err(), "the socket is closed");
    }
}

#[test]
fn a_second_signal_exits_at_once_with_128_plus_the_signal() {
    for (second, exit) in [(SIGINT, 130), (SIGTERM, 143)] {
        let mut srv = with_room(&fixture().artifact, &C8);
        // What keeps a drain from finishing: answers that take far longer than all of this.
        let ask = |_| {
            let addr = srv.addr.clone();
            std::thread::spawn(move || exchange(&addr, &request("POST", "/v1/chat/completions", &long_answer(3_900, true))))
        };
        let running: Vec<_> = (0..8).map(ask).collect();
        until_active(&srv, 8);
        drain(&mut srv);
        assert!(srv.child.try_wait().unwrap().is_none(), "the drain waits for the answers:\n{}", srv.log.join("\n"));
        srv.signal(second);
        assert_eq!(srv.wait(Duration::from_secs(60)), Some(exit), "{}", srv.log.join("\n"));
        let log = srv.log.join("\n");
        assert!(log.contains("second signal: exiting") && !log.contains("\nstopped"), "{log}");
        for answer in running {
            let answer = answer.join().unwrap().unwrap_or_default();
            assert!(!answer.contains("\"finish_reason\":\"length\""), "at once, and not when the answers are over: {answer}");
        }
    }
}

#[test]
fn a_request_never_finished_does_not_hold_the_drain_past_its_grace() {
    let mut srv = Server::start(&C8);
    let _held = half_sent_request(&srv.addr);
    let t = Instant::now();
    srv.signal(SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(0), "{}", srv.log.join("\n"));
    // The engine drained at once; half a request got one second more to become a whole one.
    assert!(t.elapsed() > Duration::from_millis(900) && t.elapsed() < Duration::from_secs(8), "{:?}", t.elapsed());
    assert!(srv.log.iter().any(|l| l == "stopped"), "{}", srv.log.join("\n"));
}

/// API_AND_CLI.md §1.3 and §6.7, with a drain that takes a while: whoever comes meanwhile is told at
/// once that the server is going down. They used to be accepted by the kernel, wait until the drain was
/// over, and be reset.
#[test]
fn whoever_comes_during_a_drain_is_answered_and_the_running_answers_are_finished() {
    // So many answers of so many tokens. Where they are over before everybody has come, it has shown nothing: once more, with
    // longer ones.
    let mut work = [(2, 900), (2, 3_900), (8, 3_900)].into_iter();
    assert!(work.any(|(answers, tokens)| answers_whoever_comes(answers, tokens)), "a server that drains does not answer");
}

fn answers_whoever_comes(answers: u32, tokens: u32) -> bool {
    let mut srv = with_room(&fixture().artifact, &C8);
    // A connection that was there before, as a client's pool keeps it.
    let mut pooled = TcpStream::connect(&srv.addr).unwrap();
    pooled.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    pooled.write_all(request("GET", "/health", "").as_bytes()).unwrap();
    let mut first = String::new();
    while !first.ends_with('}') {
        let mut buf = [0u8; 1024];
        let n = pooled.read(&mut buf).unwrap();
        first.push_str(std::str::from_utf8(&buf[..n]).unwrap());
    }
    assert!(status(&first) == 200 && !says_close(&first), "{first}");

    let ask = |i| {
        let (addr, asked) = (srv.addr.clone(), request("POST", "/v1/chat/completions", &long_answer(tokens, i % 2 == 0)));
        std::thread::spawn(move || (exchange(&addr, &asked), Instant::now()))
    };
    let running: Vec<_> = (0..answers).map(ask).collect();
    until_active(&srv, answers);
    drain(&mut srv);

    let chat = |stream| request("POST", "/v1/chat/completions", &long_answer(3, stream));
    for (ask, code, says) in [
        (request("GET", "/healthz", ""), 503, "{\"status\":\"draining\"}"),
        (request("GET", "/health", ""), 503, "{\"status\":\"draining\"}"),
        (chat(false), 503, "\"code\":\"shutting_down\""),
        (chat(true), 503, "\"code\":\"shutting_down\""),
        (request("GET", "/metrics", ""), 200, "sparkplug_requests_total{outcome=\"rejected\"} 2\n"),
        (request("GET", "/metrics", ""), 200, "sparkplug_engine_state{state=\"draining\"} 1\n"),
    ] {
        let raw = exchange(&srv.addr, &ask);
        if srv.is_over() {
            return false;
        }
        let raw = raw.unwrap_or_else(|e| panic!("{ask}\nwas not answered: {e}"));
        assert!(status(&raw) == code && raw.contains(says) && says_close(&raw), "{ask}\ngot {raw}");
    }
    let mut last = String::new();
    let read = pooled.write_all(chat(false).as_bytes()).and_then(|()| pooled.read_to_string(&mut last));
    if srv.is_over() {
        return false;
    }
    read.unwrap();
    assert!(status(&last) == 503 && last.contains("\"code\":\"shutting_down\"") && says_close(&last), "{last}");
    let all_answered = Instant::now();

    for (i, r) in running.into_iter().enumerate() {
        let (raw, ended) = r.join().unwrap();
        let raw = raw.unwrap_or_else(|e| panic!("answer {i} was cut off: {e}"));
        assert!(ended > all_answered, "answer {i} was over before the drain could show anything");
        assert!(status(&raw) == 200 && raw.contains("\"finish_reason\":\"length\""), "{raw}");
        let letters = raw.matches("\"content\":\"a\"").count() + raw.matches(&"a".repeat(tokens as usize)).count() * tokens as usize;
        assert_eq!(letters, tokens as usize, "{raw}");
    }
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(0), "{}", srv.log.join("\n"));
    assert!(srv.log.iter().any(|l| l == "stopped"), "{}", srv.log.join("\n"));
    assert!(TcpStream::connect(&srv.addr).is_err(), "the socket is closed");
    true
}

/// A chat request with a prompt of about `words` words.
fn ask(words: usize) -> String {
    format!("{{\"model\":\"nemochonk-nano\",\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}", "hello ".repeat(words))
}

/// API_AND_CLI.md §1.3, exit code 9: a request whose logits are not numbers ends alone, but not one after the other. With
/// the fourth it is the engine's fault: the request is answered, and then the process ends — by itself, where it would
/// answer 500 until somebody restarted it.
#[test]
fn numeric_faults_that_keep_coming_end_the_server_with_exit_code_9() {
    let dir = tempfile::tempdir().unwrap();
    let (bad, trace) = (faulty_artifact(dir.path()), dir.path().join("trace.jsonl"));
    let mut srv = Server::try_start_on(&bad, &["--trace-out", s(&trace)]).unwrap_or_else(|e| panic!("{e:?}"));
    // A connection in the middle of a request does not keep a failed server alive.
    let _held = half_sent_request(&srv.addr);
    let t = Instant::now();
    for _ in 0..4 {
        assert_eq!(srv.get("/healthz").0, 200);
        let (status, body) = http_post(&srv.addr, "/v1/chat/completions", &ask(1));
        assert_eq!(status, 500, "{body}");
        assert!(body.contains("\"numeric_fault\"") && body.contains("non-finite logits"), "{body}");
    }
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(9), "{}", srv.log.join("\n"));
    assert!(t.elapsed() < Duration::from_secs(8), "{:?}", t.elapsed());
    let log = srv.log.join("\n");
    assert!(log.contains("sparkplug: the engine failed: non-finite logits, again and again"), "{log}");
    assert!(!log.contains("\nstopped"), "it did not stop, it failed: {log}");
    assert!(TcpStream::connect(&srv.addr).is_err(), "the socket is closed");
    // The flight recorder is flushed on this way out too: it is what one looks at next.
    let trace = std::fs::read_to_string(&trace).unwrap();
    assert!(trace.lines().any(|l| l.contains("\"failed\"")), "{trace}");
}

/// A drain in which the engine fails did not end well: exit 9, not 0. If the fault is the first one, it is the request's,
/// and the server stops as it was told to. The answer runs when the signal arrives, and it has numbers until this test has
/// seen the drain: the fault cannot come before it.
#[test]
fn a_fault_while_draining_is_exit_code_9_too() {
    for (before, exit) in [(3, 9), (0, 0)] {
        let dir = tempfile::tempdir().unwrap();
        let artifact = dir.path().join("tiny.splug");
        std::fs::copy(&fixture().artifact, &artifact).unwrap();
        spoil(&artifact, b'~');
        let mut srv = with_room(&artifact, &[]);
        for _ in 0..before {
            let (status, body) = http_post(&srv.addr, "/v1/chat/completions", &ask(1).replace("hello", "~"));
            assert!(status == 500 && body.contains("\"numeric_fault\""), "{status}: {body}");
        }
        let addr = srv.addr.clone();
        // It says nothing but "a", for far longer than it takes to see the drain.
        let running = std::thread::spawn(move || http_post(&addr, "/v1/chat/completions", &long_answer(3_900, false)));
        until_active(&srv, 1);
        drain(&mut srv);
        assert!(!running.is_finished(), "the answer was over before the fault");
        spoil(&artifact, b'a');
        assert_eq!(srv.wait(Duration::from_secs(60)), Some(exit), "{}", srv.log.join("\n"));
        let log = srv.log.join("\n");
        let failed = log.contains("sparkplug: the engine failed while draining: non-finite logits, again and again");
        assert_eq!((failed, log.contains("\nstopped")), (exit == 9, exit == 0), "{log}");
        let (status, body) = running.join().unwrap();
        assert!(status == 500 && body.contains("\"numeric_fault\""), "{status}: {body}");
    }
}

/// The warm-up step is the first forward pass of a server started with `--warmup`: if the device
/// cannot run it, the server never listens.
#[test]
fn a_fault_in_the_warm_up_step_is_exit_code_9_before_the_socket_opens() {
    let dir = tempfile::tempdir().unwrap();
    let (exit, log) = Server::try_start_on(&faulty_artifact(dir.path()), &["--warmup"]).err().expect("a server that cannot run a step");
    assert_eq!(exit, Some(9), "{log}");
    assert!(log.contains("sparkplug: warm-up step: ") && log.contains("non-finite logits"), "{log}");
}

/// Of `run` nobody but the one request wants anything: its fault is the end of the process, whosever it is.
#[test]
fn a_fault_under_run_is_exit_code_9() {
    let dir = tempfile::tempdir().unwrap();
    let out = run(&["run", s(&faulty_artifact(dir.path())), "-p", "hello"]);
    assert_eq!(code(&out), 9, "{}", stderr(&out));
    assert!(stderr(&out).contains("non-finite logits"), "{}", stderr(&out));
}

/// Holds a thread where it is, as a driver that does not answer holds whoever has called it. Only the thread
/// that made this can let it go.
struct Held(libc::pid_t);

/// Whether the server says something about its requests within a moment. It reads that under a lock which its engine takes
/// too.
fn answers(srv: &Server) -> bool {
    let mut c = TcpStream::connect(&srv.addr).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    c.write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
    c.read_exact(&mut [0]).is_ok()
}

impl Held {
    /// The engine's thread of `srv`; `None` where one process may not do that to another. Not in the middle of a change to
    /// what it shares with the others, where no driver is called and nobody else would get on either: then it goes on for a
    /// moment.
    fn engine(srv: &Server) -> Option<Held> {
        let name = |task: &std::fs::DirEntry| std::fs::read_to_string(task.path().join("comm")).unwrap_or_default();
        // The kernel keeps 15 characters of a thread's name.
        let mut tasks = std::fs::read_dir(format!("/proc/{}/task", srv.child.id())).unwrap().map(|t| t.unwrap());
        let task = tasks.find(|t| name(t).trim() == "sparkplug-engin").expect("no thread of the engine");
        let thread: libc::pid_t = task.file_name().to_str().unwrap().parse().unwrap();
        let held = Held(thread);
        if !held.ask(libc::PTRACE_SEIZE) {
            eprintln!("skipped: ptrace: {}", std::io::Error::last_os_error());
            return None;
        }
        let deadline = Instant::now() + HANGS;
        loop {
            assert!(held.ask(libc::PTRACE_INTERRUPT) && held.changes(HANGS), "it does not stop");
            if answers(srv) {
                return Some(held);
            }
            assert!(Instant::now() < deadline, "the server does not answer while its engine is held");
            assert!(held.ask(libc::PTRACE_CONT));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// One request to the kernel about the thread.
    fn ask(&self, request: libc::c_uint) -> bool {
        let none = std::ptr::null_mut::<libc::c_void>();
        // SAFETY: none of the requests made here reads or writes memory of this process; the thread is one of our own child's.
        unsafe { libc::ptrace(request, self.0, none, none) == 0 }
    }

    /// Waits until the thread has stopped, or has ended: before somebody has asked for that, its process is
    /// not over for its parent.
    fn changes(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut status = 0;
        // SAFETY: `status` outlives the call.
        while unsafe { libc::waitpid(self.0, &mut status, libc::__WALL | libc::WNOHANG) } == 0 {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }
}

impl Drop for Held {
    /// A process is not over while one of its threads is held, not even if it is killed: a test that fails would wait for it
    /// and say nothing. Only a thread that has stopped can be let go, and one that is in the kernel stops when it comes out.
    fn drop(&mut self) {
        // SAFETY: nothing is written where the pointer is null. There is nothing to wait for once the thread is gone.
        while !self.ask(libc::PTRACE_DETACH) && unsafe { libc::waitpid(self.0, std::ptr::null_mut(), libc::__WALL) } > 0 {}
    }
}

/// The engine is in a call that does not come back. It cannot say so; the server notices that nothing comes of its
/// requests, answers them, and ends for a supervisor to start another one.
#[test]
fn an_engine_that_hangs_ends_the_server_with_exit_code_9() {
    let mut srv = Server::start(&["--stall-timeout", "2"]);
    let Some(engine) = Held::engine(&srv) else { return };
    // Nobody wants anything from it: that is no reason to end.
    std::thread::sleep(Duration::from_secs(3));
    assert!(srv.child.try_wait().unwrap().is_none(), "{}", srv.log.join("\n"));
    let t = Instant::now();
    let (status, body) = http_post(&srv.addr, "/v1/chat/completions", &ask(1));
    assert!(t.elapsed() >= Duration::from_secs(2), "{:?}", t.elapsed());
    assert!(status == 500 && body.contains("\"device_fault\""), "{status}: {body}");
    assert!(engine.changes(Duration::from_secs(20)), "the process does not end:\n{}", srv.log.join("\n"));
    assert_eq!(srv.wait(Duration::from_secs(10)), Some(9), "{}", srv.log.join("\n"));
    assert!(t.elapsed() < Duration::from_secs(15), "{:?}", t.elapsed());
    let log = srv.log.join("\n");
    assert!(log.contains("sparkplug: the engine stands still: nothing has come of ") && !log.contains("\nstopped"), "{log}");
}

/// The same in a drain, where nobody has asked for anything: it ends a moment after its grace, and not when the
/// supervisor loses its patience and kills it.
#[test]
fn an_engine_that_hangs_does_not_hold_up_the_drain() {
    let mut srv = Server::start(&["--stall-timeout", "1", "--shutdown-grace", "1"]);
    let Some(engine) = Held::engine(&srv) else { return };
    let t = Instant::now();
    srv.signal(SIGTERM);
    assert!(engine.changes(Duration::from_secs(20)), "the process does not end:\n{}", srv.log.join("\n"));
    assert_eq!(srv.wait(Duration::from_secs(10)), Some(9), "{}", srv.log.join("\n"));
    assert!(t.elapsed() > Duration::from_secs(2) && t.elapsed() < Duration::from_secs(12), "{:?}", t.elapsed());
    assert!(srv.log.iter().any(|l| l.contains("sparkplug: the engine hangs: it has not stopped at the end of the drain")), "{}", srv.log.join("\n"));
}

/// Nor does an answer that was under way, with a conversation to save: an engine that hangs saves nothing, so it does
/// not get the time for it.
#[test]
fn an_engine_that_hangs_gets_no_time_to_save() {
    let dir = tempfile::tempdir().unwrap();
    let mut srv = with_room(&fixture().artifact, &["--stall-timeout", "4", "--shutdown-grace", "1", "--ssd-cache", s(dir.path())]);
    let addr = srv.addr.clone();
    let client = std::thread::spawn(move || http_post(&addr, "/v1/chat/completions", &long_answer(3_900, false)));
    until_active(&srv, 1);
    let Some(engine) = Held::engine(&srv) else { return };
    let t = Instant::now();
    srv.signal(SIGTERM);
    assert!(engine.changes(Duration::from_secs(40)), "the process does not end:\n{}", srv.log.join("\n"));
    assert_eq!(srv.wait(Duration::from_secs(10)), Some(9), "{}", srv.log.join("\n"));
    // The grace, the four seconds after which it hangs, and two until nobody waits for it. Saving would have had twenty.
    assert!(t.elapsed() < Duration::from_secs(16), "{:?}", t.elapsed());
    let (status, body) = client.join().unwrap();
    assert!(status == 503 && body.contains("\"shutting_down\""), "{status}: {body}");
}

/// The disk of the flight record is full. No request suffers for that: what is lost is counted, and the exit code
/// says that the file is not what was asked for.
#[test]
fn a_flight_record_that_cannot_be_written_costs_no_request() {
    let mut srv = Server::start(&["--trace-out", "/dev/full"]);
    let deadline = Instant::now() + Duration::from_secs(20);
    // The recorder notices at its first write, which is a moment after the start.
    while metric(&srv.get("/metrics").1, "sparkplug_telemetry_records_dropped_total") == Some(0.0) {
        let (status, body) = http_post(&srv.addr, "/v1/chat/completions", &ask(1));
        assert_eq!(status, 200, "{body}");
        assert!(Instant::now() < deadline, "no record is lost on a full disk");
    }
    assert_eq!(srv.get("/healthz").0, 200);
    srv.signal(SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(6), "{}", srv.log.join("\n"));
    let log = srv.log.join("\n");
    assert!(log.contains("sparkplug: --trace-out: No space left on device"), "{log}");
}

/// `--queue-timeout`: whoever waits for longer is told, and may ask another server.
#[test]
fn a_request_waits_no_longer_than_the_queue_timeout() {
    let mut command = common::bin();
    command.args(["serve", s(&fixture().artifact), "--port", "0", "--checkpoint-budget", "64MiB", "--max-context", "4096"]);
    command.args(["--max-concurrency", "1", "--queue-timeout", "1"]);
    let srv = Server::try_start(command).unwrap_or_else(|e| panic!("{e:?}"));
    let addr = srv.addr.clone();
    let first = std::thread::spawn(move || exchange(&addr, &request("POST", "/v1/chat/completions", &long_answer(3_900, true))));
    let deadline = Instant::now() + Duration::from_secs(20);
    while metric(&srv.get("/metrics").1, "sparkplug_active_requests") != Some(1.0) {
        assert!(Instant::now() < deadline, "the first request never ran");
    }
    let t = Instant::now();
    let (status, body) = http_post(&srv.addr, "/v1/chat/completions", &long_answer(3, false));
    let waited = t.elapsed();
    assert!(status == 503 && body.contains("\"queue_timeout\"") && waited >= Duration::from_secs(1), "{status} after {waited:?}: {body}");
    drop(srv);
    let _ = first.join().unwrap();
}

#[test]
fn clients_that_go_away_leave_the_server_whole() {
    let mut srv = Server::start(&C8);
    let chat = "{\"model\":\"nemochonk-nano\",\"stream\":true,\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    let post = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len());
    let cut_body =
        format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", chat.len(), &chat[..20]);
    let addr = srv.addr.clone();
    let clients: Vec<_> = (0..8)
        .map(|c| {
            let (addr, post, cut_body) = (addr.clone(), post.clone(), cut_body.clone());
            std::thread::spawn(move || {
                for i in 0..24 {
                    let Ok(mut s) = TcpStream::connect(&addr) else { continue };
                    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                    match (c + i) % 6 {
                        // Connects and leaves.
                        0 => {}
                        // Half a request line.
                        1 => drop(s.write_all(b"GET /heal")),
                        // A whole request, gone before the answer is read.
                        2 => drop(s.write_all(post.as_bytes())),
                        // A body that stops short of its Content-Length.
                        3 => drop(s.write_all(cut_body.as_bytes())),
                        // Not HTTP.
                        4 => drop(s.write_all(&[0xff, 0x00, 0x13, 0x37, b'\r', b'\n', b'\r', b'\n'])),
                        // A whole request, the first byte of the answer, then gone mid-response.
                        _ => {
                            let _ = s.write_all(post.as_bytes());
                            let _ = s.read(&mut [0u8; 1]);
                        }
                    }
                    // Closed with data unread where the server answered: a reset, as a killed client leaves.
                    drop(s);
                }
            })
        })
        .collect();
    for c in clients {
        c.join().unwrap();
    }
    // Still serving, nothing left active or queued, nothing counted as failed. A request whose
    // client left may still be on its way from its connection to the engine when the last client
    // thread returns, so idle is what the server settles into, not what one scrape shows.
    let deadline = Instant::now() + Duration::from_secs(10);
    let metrics = loop {
        let (status, health) = srv.get("/healthz");
        assert_eq!(status, 200, "{health}");
        let metrics = srv.get("/metrics").1;
        let idle = health.contains("\"active\":0") && health.contains("\"queue_depth\":0");
        if idle && metric(&metrics, "sparkplug_engine_state{state=\"ready\"}") == Some(1.0) && metric(&metrics, "sparkplug_active_requests") == Some(0.0) {
            break metrics;
        }
        assert!(Instant::now() < deadline, "requests left behind: {health}\n{metrics}");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(metric(&metrics, "sparkplug_requests_total{outcome=\"failed\"}"), Some(0.0), "{metrics}");
    // And it still drains cleanly.
    srv.signal(SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(0), "{}", srv.log.join("\n"));
    assert!(!srv.log.iter().any(|l| l.contains("panicked")), "{}", srv.log.join("\n"));
}

#[test]
fn the_start_up_switches_each_do_what_they_say() {
    // --warmup: one decode step before ready, counted in its own stage and in the engine's token
    // counters. It is not a chat request: `requests_total` counts those, by how the client saw
    // them end.
    let warm = Server::start(&["--warmup"]);
    let metrics = warm.get("/metrics").1;
    assert_eq!(metric(&metrics, "sparkplug_generation_tokens_total"), Some(1.0), "{metrics}");
    assert_eq!(metric(&metrics, "sparkplug_requests_total{outcome=\"length\"}"), Some(0.0), "{metrics}");
    let cold = Server::start(&[]);
    let cold_metrics = cold.get("/metrics").1;
    assert_eq!(metric(&cold_metrics, "sparkplug_generation_tokens_total"), Some(0.0), "{cold_metrics}");
    assert!(metric(&metrics, "sparkplug_cold_start_seconds{stage=\"warmup\"}").unwrap() > 0.0);
    // --serial-start prepares the artifact after the backend instead of beside it: the same server.
    let serial = Server::start(&["--serial-start"]);
    assert_eq!(serial.get("/healthz").0, 200);
    // --mlock on locks what the kernels read from the mapping and says so; off locks nothing.
    let locked = Server::start(&["--mlock", "on"]);
    assert!(locked.log.iter().any(|l| l.contains("memory plan: ") && l.contains(" locked)")), "{}", locked.log.join("\n"));
    let unlocked = Server::start(&["--mlock", "off"]);
    assert!(unlocked.log.iter().any(|l| l.contains("memory plan: ")) && !unlocked.log.iter().any(|l| l.contains(" locked)")), "{}", unlocked.log.join("\n"));
    // A port already taken is an I/O error, reported before the artifact is read.
    let port = warm.addr.rsplit(':').next().unwrap();
    let o = run(&["serve", s(&fixture().artifact), "--port", port, "--max-context", "1024", "--checkpoint-budget", "64MiB", "--log-level", "info"]);
    assert_eq!(code(&o), 6, "{}", stderr(&o));
    assert!(stderr(&o).contains("bind 127.0.0.1:") && !stderr(&o).contains("artifact loaded"), "{}", stderr(&o));
}

/// The threads of a process by their names, of which the system keeps 15 letters, each with the CPUs it may
/// run on.
#[cfg(target_os = "linux")]
fn threads(srv: &Server) -> Vec<(String, CpuSet)> {
    let tasks = std::fs::read_dir(format!("/proc/{}/task", srv.child.id())).unwrap();
    // One that has ended since it was listed is none.
    let of = |task: std::io::Result<std::fs::DirEntry>| std::fs::read_to_string(task.ok()?.path().join("status")).ok();
    let field = |status: &str, name: &str| status.lines().find_map(|l| l.strip_prefix(name)).unwrap().trim().to_string();
    tasks.filter_map(of).map(|status| (field(&status, "Name:"), field(&status, "Cpus_allowed_list:").parse().unwrap())).collect()
}

/// `--cpu-affinity`, as the system has it in its books: the engine thread on its own CPUs, all others on
/// theirs, whoever made them and whenever.
#[cfg(target_os = "linux")]
#[test]
fn cpu_affinity_tells_the_engine_thread_from_all_others() {
    let ours = allowed().unwrap();
    let one: CpuSet = ours.iter().last().unwrap().to_string().parse().unwrap();
    let runs = |engine: &CpuSet, rest: &CpuSet| format!("the engine thread runs on CPUs {engine}, everything else on {rest}");
    // What there is to have depends on the machine; that a GB10 gives 15-19 and 5-9 is tested where the
    // topology is.
    let (auto, came_of_it) = match Topology::read(Path::new(SYSFS)).place(Some(&ours)) {
        Ok(p) => (runs(&p.engine, &p.rest), (p.engine, p.rest)),
        Err(why) => (format!("{why}, so the threads run where the system puts them"), (ours.clone(), ours.clone())),
    };
    let some = format!("{one},1023");
    let mut answers = vec![];
    // The flag, what the log says of it, and the CPUs of the engine thread and of all others.
    for (flag, says, (engine, rest)) in [
        (&[][..], None, (ours.clone(), ours.clone())),
        (&["--cpu-affinity", "auto"], Some(auto), came_of_it),
        (&["--cpu-affinity", &some], Some(runs(&one, &one)), (one.clone(), one.clone())),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let srv = Server::start(&[&["--ssd-cache", s(dir.path())], flag].concat());
        answers.push(chat(&srv, "hello").0);
        let said: Vec<&String> = srv.log.iter().filter(|l| l.contains("--cpu-affinity")).collect();
        assert!(said.len() == says.iter().len() && says.iter().all(|says| said[0].ends_with(&format!("{}: {says}", flag.join(" ")))), "{says:?}: {said:?}");
        let threads = threads(&srv);
        let has = |name: &str| threads.iter().any(|(n, _)| n.starts_with(name));
        assert!(has("sparkplug-engin") && has("tokio-r") && has("spk-ssd-writer"), "{threads:?}");
        for (name, cpus) in &threads {
            assert_eq!(cpus, if name == "sparkplug-engin" { &engine } else { &rest }, "{flag:?}: {name} of {threads:?}");
        }
    }
    assert!(answers.iter().all(|a| *a == answers[0]), "the same tokens wherever they are made: {answers:?}");
}

#[test]
fn verify_payload_catches_a_damaged_payload_that_a_normal_start_does_not_read() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.splug");
    let mut bytes = std::fs::read(&f.artifact).unwrap();
    let header = sparkplug_format::header::FileHeader::decode(&bytes[..256]).unwrap();
    bytes[header.payload_offset as usize + 100] ^= 0x10;
    std::fs::write(&bad, &bytes).unwrap();
    // The serving path checks the header, the footer and the index — not 31.8 GB of payload.
    let started = Server::try_start_on(&bad, &[]);
    assert!(started.is_ok(), "{:?}", started.err());
    drop(started);
    // --verify-payload hashes every section before ready: exit 3, invalid artifact.
    let (exit, log) = Server::try_start_on(&bad, &["--verify-payload"]).err().expect("a damaged payload must not be served");
    assert_eq!(exit, Some(3), "{log}");
    assert!(log.contains("sparkplug: "), "{log}");
    // On a sound artifact the check passes and is reported outside the budget.
    let ok = Server::try_start_on(&f.artifact, &["--verify-payload"]).unwrap_or_else(|(c, l)| panic!("exit {c:?}:\n{l}"));
    assert!(ok.log.iter().any(|l| l.contains("startup verify-payload") && l.contains("outside the budget")), "{}", ok.log.join("\n"));
}

/// `--ram-tier` (ADR-006): there is one slot, another conversation takes it, and the first goes on
/// where it was.
#[test]
fn a_conversation_that_lost_its_slot_resumes_from_the_ram_tier() {
    let srv = Server::start(&["--max-concurrency", "1", "--ram-tier", "64MiB"]);
    assert!(srv.log.iter().any(|l| l.contains("memory plan: ") && l.contains(" · RAM tier 0.062 GiB")), "{}", srv.log.join("\n"));
    let (one, other) = ("A tiny model reads the text and writes it back. ".repeat(8), "Something else altogether, and as long. ".repeat(10));
    let (first, prompt, cached) = chat(&srv, &one);
    assert!(prompt > 128 && cached == 0, "{cached} of {prompt} tokens");
    let (_, _, shared) = chat(&srv, &other);
    // All but the last token, which is always computed.
    assert_eq!(chat(&srv, &one), (first, prompt, prompt - 1));
    let page = srv.get("/metrics").1;
    let tier = |name: &str| metric(&page, &format!("sparkplug_ram_tier_{name}")).unwrap_or_else(|| panic!("no {name} in\n{page}"));
    assert_eq!((tier("budget_bytes"), tier("restores_total")), ((64 << 20) as f64, 1.0));
    assert_eq!(tier("restored_tokens_total"), (prompt - 1 - shared) as f64, "beyond what the slot shared with the other one");
    assert!(tier("saved_total") >= 2.0 && tier("used_bytes") > 0.0 && tier("used_bytes") <= tier("budget_bytes"));
    assert!(!page.contains("ssd_prefix_cache"), "there is none");
}

/// `--kv-pool` (ADR-017): the slots share one pool. There is one slot, another conversation takes it, and the
/// first goes on where it was, out of the pages it still has. When the pool is too small for both, it does not,
/// and answers the same.
#[test]
fn a_conversation_that_lost_its_slot_resumes_from_the_pool() {
    let (one, other) = ("A tiny model reads the text and writes it back. ".repeat(8), "Something else altogether, and as long. ".repeat(10));
    let flat = Server::start(&["--max-concurrency", "1"]);
    let (first, prompt, _) = chat(&flat, &one);
    let page = flat.get("/metrics").1;
    assert_eq!(metric(&page, "sparkplug_kv_pool_pages"), Some(0.0), "there is none: {page}");
    let slots = metric(&page, "sparkplug_memory_plan_bytes{part=\"slots\"}").unwrap();
    for (positions, pages, window, stays) in [("8192", 32.0, 1024, true), ("768", 3.0, 768, false)] {
        let srv = Server::start(&["--max-concurrency", "1", "--kv-pool", positions]);
        let plan = srv.log.iter().find(|l| l.contains("memory plan: ")).unwrap();
        assert!(plan.contains(&format!("state 1 slots of up to {window} in one pool of {positions} tokens: ")), "{plan}");
        let models: Value = serde_json::from_str(&srv.get("/v1/models").1).unwrap();
        assert_eq!(models["data"][0]["max_model_len"], window);
        assert_eq!(chat(&srv, &one), (first.clone(), prompt, 0));
        chat(&srv, &other);
        let (again, _, cached) = chat(&srv, &one);
        // All but the last token, which is always computed. The template is common to both conversations.
        assert_eq!((&again, cached == prompt - 1), (&first, stays), "{cached} of {prompt} tokens");
        let page = srv.get("/metrics").1;
        let pool = |name: &str| metric(&page, &format!("sparkplug_kv_pool_{name}")).unwrap_or_else(|| panic!("no {name} in\n{page}"));
        assert_eq!((pool("pages"), pool("pages_free") + pool("pages_used")), (pages, pages));
        assert_eq!((pool("pages_reserved"), pool("pages_idle")), (0.0, pool("pages_used")), "nobody runs");
        assert_eq!((pool("evictions_total") > 0.0, pool("waits_total"), pool("ended_total")), (!stays, 0.0, 0.0), "{page}");
        // 1,024 positions a slot without a pool; the table of the slot is what comes on top.
        let kv = metric(&page, "sparkplug_state_bytes{kind=\"kv_reserved\"}").unwrap();
        let planned = metric(&page, "sparkplug_memory_plan_bytes{part=\"slots\"}").unwrap();
        assert_eq!(planned > slots, positions == "8192", "{planned} against {slots}");
        assert!(planned > kv && kv > 0.0, "{page}");
    }
}

#[test]
fn the_native_window_is_advertised_and_keeps_room_for_an_answer() {
    use sparkplug_format::fixture;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native.splug");
    let mut params: Value = serde_json::from_str(&fixture::params_json()).unwrap();
    params["max_position_embeddings"] = json!(1_048_576);
    std::fs::write(&path, fixture::wide::artifact(&params, sparkplug_core::RecipeId::MXFP4, 7).unwrap()).unwrap();
    let mut c = common::bin();
    c.args(["serve", s(&path), "--port", "0", "--checkpoint-budget", "64MiB", "--max-context", "1048576", "--kv-pool", "2097152"]);
    c.env("SPARKPLUG_LOG_LEVEL", "info");
    let srv = Server::try_start(c).unwrap();
    let models: Value = serde_json::from_str(&srv.get("/v1/models").1).unwrap();
    assert_eq!(models["data"][0]["max_model_len"], 1_048_576);
    let request = format!(r#"{{"model":"nemochonk-nano","prompt":[{}1],"max_tokens":1}}"#, "1,".repeat(1_048_575));
    let (status, body) = http_post(&srv.addr, "/v1/completions", &request);
    assert_eq!(status, 400, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["code"], "context_length_exceeded");
}

/// A prompt that the whole pool cannot hold is refused like one that the context cannot.
#[test]
fn a_prompt_longer_than_the_pool_is_refused() {
    let srv = Server::start(&["--kv-pool", "256"]);
    let ask = |text: String| http_post(&srv.addr, "/v1/completions", &json!({"model": "nemochonk-nano", "prompt": text, "max_tokens": 4}).to_string());
    let (status, answer) = ask("A tiny model reads the text and writes it back. ".repeat(20));
    assert!(status == 400 && answer.contains("context_length_exceeded"), "{status}: {answer}");
    let (status, answer) = ask("A tiny model".into());
    assert_eq!(status, 200, "{answer}");
}

/// A dense model has no GDP state. A prefix of it resumes at any position, also from the RAM tier; the
/// SSD prefix cache does not know how, says so, and stays out of it.
#[test]
fn a_dense_model_resumes_from_the_ram_tier_and_leaves_the_ssd_alone() {
    let dir = tempfile::tempdir().unwrap();
    let args = ["--max-concurrency", "1", "--ram-tier", "64MiB", "--ssd-cache", s(dir.path())];
    let srv = Server::try_start_on(&dense_fixture().artifact, &args).unwrap_or_else(|(c, l)| panic!("exit {c:?}:\n{l}"));
    assert!(srv.log.iter().any(|l| l.contains("--ssd-cache: not used")), "{}", srv.log.join("\n"));
    let (one, other) = ("A tiny model reads the text and writes it back. ".repeat(8), "Something else altogether, and as long. ".repeat(10));
    let (first, prompt, cached) = chat(&srv, &one);
    assert_eq!(cached, 0);
    chat(&srv, &other);
    assert_eq!(chat(&srv, &one), (first, prompt, prompt - 1));
    let page = srv.get("/metrics").1;
    assert_eq!(metric(&page, "sparkplug_ram_tier_restores_total"), Some(1.0), "{page}");
    assert!(!page.contains("ssd_prefix_cache"));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "nothing is written");
}

#[test]
fn a_ram_tier_too_small_for_one_restore_point_is_a_usage_error() {
    let (code, log) = Server::try_start_on(&fixture().artifact, &["--ram-tier", "1KiB"]).err().expect("it started");
    assert_eq!(code, Some(2), "{log}");
    assert!(log.contains("--ram-tier: ") && log.contains("cannot hold one restore point"), "{log}");
}

/// `--k-policy`, `--step-costs`, `--host-drafter` and `--host-drafts` (ADR-003): who drafts, and how much,
/// changes the steps of an answer and not the answer. `/v1/models` says whether there is one K.
#[test]
fn whoever_drafts_the_answer_is_the_same() {
    let text = "one two three four five six seven eight nine ten ".repeat(6);
    let ask = |srv: &Server, more: Value| {
        let mut q = json!({"max_tokens": 120, "messages": [{"role": "user", "content": text}]});
        q.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let mut message = chat_with(srv, q).0;
        // The id of a tool call is drawn for each answer.
        message.get_mut("tool_calls").and_then(Value::as_array_mut).into_iter().flatten().for_each(|call| call["id"] = Value::Null);
        message
    };
    let mut answers = vec![];
    for (flags, stated) in [
        (&["--k-policy", "fixed"][..], json!(2)),
        (&[], json!("auto")),
        (&["--mtp-k", "0"], json!(0)),
        (&["--host-drafter", "hybrid", "--step-costs", "row=0.1"], json!("auto")),
        (&["--host-drafter", "hybrid", "--host-drafts", "3", "--k-policy", "fixed", "--mtp-k", "1"], json!(1)),
    ] {
        let srv = Server::start(flags);
        let models: Value = serde_json::from_str(&srv.get("/v1/models").1).unwrap();
        assert_eq!(models["data"][0]["x_sparkplug"]["mtp_k"], stated, "{flags:?}");
        answers.push(ask(&srv, json!({"x_mtp_k": 0, "x_cache": "bypass"})));
        answers.push(ask(&srv, json!({"x_cache": "bypass"})));
        // By now the text is in the prefix cache, and a request that names its K has it.
        answers.push(ask(&srv, json!({"x_mtp_k": 1})));
    }
    assert!(answers.iter().all(|a| *a == answers[0]), "{answers:#?}");
}

/// `--ssd-cache` (ADR-008): what a server had in its prefix cache when it was stopped is there for
/// the next one.
#[test]
fn a_conversation_resumes_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("prefixes");
    let text = "A tiny model reads the text and writes it back. ".repeat(8);
    let mut answers = vec![];
    for start in 0..3 {
        let mut srv = Server::start(&["--ssd-cache", s(&cache)]);
        let opened = srv.log.iter().find(|l| l.contains("SSD prefix cache ")).unwrap_or_else(|| panic!("{}", srv.log.join("\n")));
        assert_eq!(opened.contains("restore points 0,"), start == 0, "{opened}");
        // Before the first request: from then on there may be one more at any moment.
        let page = srv.get("/metrics").1;
        assert_eq!(metric(&page, "sparkplug_ssd_prefix_cache_live_checkpoints").map(|n| n > 0.0), Some(start > 0), "{page}");
        let (answer, prompt, cached) = chat(&srv, &text);
        // The whole prompt but its last token, which is always computed: there is nothing to prefill.
        assert_eq!(cached, if start == 0 { 0 } else { prompt - 1 }, "start {start}: of {prompt} tokens");
        answers.push(answer);
        let page = srv.get("/metrics").1;
        let ssd = |name: &str| metric(&page, &format!("sparkplug_ssd_prefix_cache_{name}")).unwrap_or_else(|| panic!("no {name} in\n{page}"));
        assert_eq!((ssd("restores_total"), ssd("restored_tokens_total")), ((start > 0) as u8 as f64, cached as f64));
        assert_eq!((ssd("budget_bytes"), ssd("writes_disabled")), ((64u64 << 30) as f64, 0.0));
        // At once: the drain writes what is not on the drive yet.
        srv.signal(SIGTERM);
        assert_eq!(srv.wait(Duration::from_secs(60)), Some(0), "{}", srv.log.join("\n"));
    }
    assert!(answers.iter().all(|a| *a == answers[0]), "{answers:#?}");
}

/// `--ssd-cache-write-rate` is for a server that others share the drive with. One that is shutting down has nothing
/// left to be considerate for: at 4 KiB a second this conversation would take minutes.
#[test]
fn a_drain_saves_as_fast_as_it_can() {
    let dir = tempfile::tempdir().unwrap();
    let flags = ["--ssd-cache", s(dir.path()), "--ssd-cache-write-rate", "4KiB"];
    let text = "A tiny model reads the text and writes it back. ".repeat(16);
    let mut srv = Server::start(&flags);
    assert_eq!(metric(&srv.get("/metrics").1, "sparkplug_ssd_prefix_cache_write_rate_limit_bytes"), Some(4096.0));
    // The first save of a server is free, and what comes after it waits.
    for start in ["", "Another one. ", "And one more. "] {
        chat(&srv, &format!("{start}{text}"));
    }
    let t = Instant::now();
    srv.signal(SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(60)), Some(0), "{}", srv.log.join("\n"));
    assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
    let srv = Server::start(&flags);
    for start in ["", "Another one. ", "And one more. "] {
        let (_, prompt, cached) = chat(&srv, &format!("{start}{text}"));
        assert_eq!(cached, prompt - 1, "{start:?}");
    }
}

/// The log goes to a file on a disk that is full. That costs its lines, and nothing else: no request, and not the
/// exit code.
#[test]
fn a_log_that_cannot_be_written_is_no_reason_to_stop() {
    let full = || std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
    let port = common::free_port().to_string();
    let command = |artifact: &Path| {
        let mut c = common::bin();
        c.args(["serve", s(artifact), "--port", &port, "--max-context", "1024", "--checkpoint-budget", "64MiB", "--shutdown-grace", "20"]);
        c.env("SPARKPLUG_LOG_LEVEL", "info").stdin(std::process::Stdio::null()).stderr(full());
        c
    };
    let mut server = Running(command(&fixture().artifact).spawn().unwrap());
    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(60);
    while TcpStream::connect(&addr).is_err() {
        assert!(server.0.try_wait().unwrap().is_none() && Instant::now() < deadline, "it does not start");
        std::thread::sleep(Duration::from_millis(20));
    }
    let (address, answer) = (addr.clone(), request("POST", "/v1/chat/completions", &long_answer(900, true)));
    let open = std::thread::spawn(move || exchange(&address, &answer).unwrap());
    while !common::http_get(&addr, "/healthz").1.contains("\"active\":1") {
        assert!(Instant::now() < deadline, "the request never ran");
    }
    // SAFETY: `kill` takes a pid and a signal number; the pid is our own child's, not yet waited for.
    unsafe { libc::kill(server.0.id() as libc::pid_t, SIGTERM) };
    let raw = open.join().unwrap();
    assert!(raw.contains("\"finish_reason\":\"length\"") && raw.contains("[DONE]"), "the drain cut it off: {raw}");
    assert_eq!(server.wait(Duration::from_secs(60)), Some(0));
    // A failure keeps its exit code, which tells the supervisor what to do.
    let missing = command(Path::new("/no/such.splug")).status().unwrap();
    assert_eq!(missing.code(), Some(6));
}

/// The operator asked for the SSD prefix cache: a server that cannot use the directory does not
/// start without it.
#[test]
fn a_directory_that_cannot_be_used_fails_the_start_with_exit_code_6() {
    let dir = tempfile::tempdir().unwrap();
    let refused = |dir: &Path, why: &str| {
        let (code, log) = Server::try_start_on(&fixture().artifact, &["--ssd-cache", s(dir)]).err().expect("it started");
        assert_eq!(code, Some(6), "{log}");
        assert!(log.contains(why) && log.contains(s(dir)), "{log}");
    };
    // Somebody's files.
    let mine = dir.path().join("mine");
    std::fs::create_dir(&mine).unwrap();
    std::fs::write(mine.join("notes.txt"), "not a cache").unwrap();
    refused(&mine, "not an SSD prefix cache directory");
    assert_eq!(std::fs::read_dir(&mine).unwrap().count(), 1, "it is left as it was");
    // The same model, served twice.
    let cache = dir.path().join("prefixes");
    let _first = Server::start(&["--ssd-cache", s(&cache)]);
    refused(&cache, "SSD prefix cache is in use");
}

/// A drive that is full is nobody's mistake, and it may be so at any restart: a server that can save nothing serves
/// all the same, and what was saved before is still there for it. A process that may write no byte to any file stands
/// in for the drive, and is worse than one: there a file can still be written where it has storage (`store::tests` in
/// sparkplug-ssd-cache).
#[test]
fn a_full_drive_does_not_keep_a_server_from_starting() {
    let dir = tempfile::tempdir().unwrap();
    let (used, new) = (dir.path().join("used"), dir.path().join("new"));
    let text = "A tiny model reads the text and writes it back. ".repeat(8);
    let stopped = |mut srv: Server| {
        srv.signal(SIGTERM);
        assert_eq!(srv.wait(Duration::from_secs(60)), Some(0), "{}", srv.log.join("\n"));
        srv.log.join("\n")
    };
    let on_a_full_drive = |cache: &Path| {
        let mut c = common::bin_under("trap '' XFSZ; ulimit -f 0");
        c.args(["serve", s(&fixture().artifact), "--port", "0", "--max-context", "1024", "--checkpoint-budget", "64MiB", "--ssd-cache", s(cache)]);
        Server::try_start(c).unwrap_or_else(|(code, log)| panic!("exit code {code:?}: {log}"))
    };
    let ssd = |srv: &Server, name: &str| metric(&srv.get("/metrics").1, &format!("sparkplug_ssd_prefix_cache_{name}"));

    let srv = Server::start(&["--ssd-cache", s(&used)]);
    let (answer, prompt, _) = chat(&srv, &text);
    stopped(srv);
    // A new directory takes a few blocks, so there the server goes on without the cache.
    let (goes_on, without) = (("WARN", "going on with the manifest that is there"), ("ERROR", "no room: "));
    for (cache, cached, off, (level, why)) in [(&used, prompt - 1, 0.0, goes_on), (&new, 0, 1.0, without)] {
        let srv = on_a_full_drive(cache);
        assert_eq!(chat(&srv, &text), (answer.clone(), prompt, cached));
        assert_eq!((ssd(&srv, "writes_disabled"), ssd(&srv, "budget_bytes")), (Some(off), Some((64u64 << 30) as f64)));
        let log = stopped(srv);
        assert!(log.lines().any(|line| [level, why, s(cache)].iter().all(|part| line.contains(part))), "{log}");
    }
    // With room again both are caches like any other, and what was saved is there.
    for (cache, cached) in [(&used, prompt - 1), (&new, 0), (&new, prompt - 1)] {
        let srv = Server::start(&["--ssd-cache", s(cache)]);
        assert_eq!((chat(&srv, &text), ssd(&srv, "writes_disabled")), ((answer.clone(), prompt, cached), Some(0.0)));
        stopped(srv);
    }
}

/// `run` leaves its prefix for the next `run`.
#[test]
fn a_run_resumes_from_the_run_before() {
    let dir = tempfile::tempdir().unwrap();
    let text = "A tiny model reads the text and writes it back. ".repeat(8);
    let runs: Vec<Value> = (0..2)
        .map(|_| {
            let artifact = s(&fixture().artifact);
            let o = run(&[
                "run",
                artifact,
                "--max-context",
                "1024",
                "--ssd-cache",
                s(dir.path()),
                "--json",
                "--max-tokens",
                "24",
                "--temperature",
                "0",
                "-p",
                &text,
            ]);
            assert_eq!(code(&o), 0, "{}", stderr(&o));
            serde_json::from_slice(&o.stdout).unwrap()
        })
        .collect();
    let cached: Vec<_> = runs.iter().map(|r| r["usage"]["cached_tokens"].as_u64().unwrap()).collect();
    assert!(cached[0] == 0 && cached[1] >= 128, "{cached:?}");
    assert_eq!(runs[0]["token_ids"], runs[1]["token_ids"]);
}

//! A whole server with a very small model, over HTTP. Its own `/metrics` and its trace are enough to name an engine
//! that hangs and one that has failed. `examine` finds the series and the kinds of spans by their names, and this
//! notices when one of them is called something else, or when the two say different things of the same steps.
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::Arc;
use std::thread::{sleep, spawn, JoinHandle};
use std::time::{Duration, Instant};

use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, HeadConfig, RouterConfig};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::DraftSource;
use sparkplug_core::testing::{Gate, InterposedBackend};
use sparkplug_core::{Health, HostStatePool, ModelArch, PoolConfig, RecipeId};
use sparkplug_diag::{part, read, trace, write, Meta, Part, Reason, Redactor, Report};
use sparkplug_format::{MemStore, Tekken};
use sparkplug_server::{AppState, ServerConfig};

const WORDS: &str = "what somebody asked";
const SHORT: &str = r#""max_tokens": 6"#;
/// What a caller sends that has a trace of its own. A server may note it before the engine has the request.
const CALLER: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
/// Nothing here takes so long, unless it hangs where it should not.
const LONG: Duration = Duration::from_secs(60);

struct Server {
    engine: Arc<Engine>,
    addr: SocketAddr,
    /// The next prompt waits at the gate.
    hold: Arc<AtomicBool>,
    gate: Gate,
    /// Every prompt fails.
    fail: Arc<AtomicBool>,
    asked: AtomicU32,
    _runtime: tokio::runtime::Runtime,
}

/// It works on so many requests at a time.
fn server(slots: u32) -> Server {
    let dir = tempfile::tempdir().unwrap();
    let (_, artifact) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
    let weights = Arc::new(MemStore::from_bytes(&std::fs::read(artifact.output).unwrap()).unwrap());
    let tokenizer = Arc::new(Tekken::from_store(weights.as_ref()).unwrap());
    let arch = sparkplug_models::arch_from_store(weights.as_ref(), &RouterConfig::default()).unwrap();
    let mut reference = ReferenceBackend::new();
    let pool = PoolConfig { slots, capacity_tokens: 1024, checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut reference).unwrap();

    let (hold, fail) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (holds, fails) = (hold.clone(), fail.clone());
    // Where a prompt begins, and not in what the engine does on its own.
    let begins = |call: &KernelCall<'_>| matches!(call, KernelCall::EmbedGather(a) if a.ids != 0);
    let backend = InterposedBackend::new(reference)
        .pause_on(Box::new(move |call| begins(call) && holds.swap(false, SeqCst)))
        .fail_on(Box::new(move |call| begins(call) && fails.load(SeqCst)));
    let gate = backend.gate.clone();
    let head = HeadConfig { screen: false, ..Default::default() };
    let cfg = EngineConfig { max_context: 1024, max_concurrency: slots, queue_capacity: 8, default_k: 0, head, ..Default::default() };
    let engine = Arc::new(Engine::open(cfg, EngineParts { arch, weights, backend: Box::new(backend), pool: Box::new(pool) }).unwrap());

    let state = AppState::new(engine.clone(), tokenizer, ServerConfig::default());
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    runtime.spawn(sparkplug_server::serve(listener, state, std::future::pending()));
    Server { engine, addr, hold, gate, fail, asked: AtomicU32::new(0), _runtime: runtime }
}

/// The engine's thread ends also when an assertion has failed while it was held.
impl Drop for Server {
    fn drop(&mut self) {
        self.hold.store(false, SeqCst);
        self.gate.release();
    }
}

/// One request on a connection of its own, and all that comes back.
fn http(addr: SocketAddr, what: &str, body: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(LONG)).unwrap();
    let head = format!("{what} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nTraceparent: {CALLER}\r\n");
    let head = head + &format!("Content-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all((head + body).as_bytes()).unwrap();
    let mut answer = String::new();
    s.read_to_string(&mut answer).unwrap();
    answer
}

impl Server {
    /// Each time something else: of a prompt that comes again nothing is left to compute.
    fn ask_for(&self, options: &str) -> JoinHandle<String> {
        let (addr, n) = (self.addr, self.asked.fetch_add(1, SeqCst));
        let body = format!(r#"{{"model": "nemochonk-nano", "messages": [{{"role": "user", "content": "{n} {WORDS}"}}], "temperature": 0, {options}}}"#);
        spawn(move || http(addr, "POST /v1/chat/completions", &body))
    }

    /// Two requests: the first one is held at its prompt until the gate opens, and the second one waits behind it.
    fn ask_for_both(&self, first: &str, second: &str) -> [JoinHandle<String>; 2] {
        self.hold.store(true, SeqCst);
        let first = self.ask_for(first);
        let gate = self.gate.clone();
        let held = spawn(move || gate.wait_paused());
        until("it is held", || held.is_finished());
        let second = self.ask_for(second);
        until("one waits", || self.engine.stats().queued == 1);
        [first, second]
    }

    /// What a bundle says that is made in so many seconds.
    fn report(&self, seconds: u64, reason: Reason) -> Report {
        let page = http(self.addr, "GET /metrics", "");
        // These count from zero, and `examine` says something from one on. The others show below what they are called.
        let exported = ["rejected", "dropped"].map(|result| format!("trace_export_spans_total{{result=\"{result}\"}}"));
        let names = ["head_audit_disagreements_total", "telemetry_records_dropped_total", "memory_refused_total", "numeric_faults_total"];
        for name in names.into_iter().chain(["self_checks_total{result=\"wrong\"}"]).chain(exported.iter().map(String::as_str)) {
            assert!(page.contains(&format!("\nsparkplug_{name} 0\n")), "{name}: {page}");
        }
        let failed = self.fail.load(SeqCst) as u8;
        assert!(page.contains(&format!("\nsparkplug_device_errors_total {failed}\n")), "{page}");
        let metrics = Part { path: part::METRICS, bytes: page.split_once("\r\n\r\n").unwrap().1.into() };
        let parts = [metrics, trace(self.engine.telemetry(), &[])];
        let now = Meta::now(reason, "0.1.0", "6d795e7");
        let meta = Meta { created_unix_ms: now.created_unix_ms + 1000 * seconds, ..now };
        let mut file = vec![];
        write(&parts, &meta, &Redactor::of_this_process(), &mut file).unwrap();
        assert!(!file.windows(WORDS.len()).any(|w| w == WORDS.as_bytes()));
        let report = Report::of(&read(&file[..]).unwrap());
        println!("{report}");
        report
    }
}

/// What is wrong. That a step took long, or came late, is what a busy machine adds.
fn wrong(report: &Report) -> Vec<&str> {
    report.findings.iter().map(|f| f.kind.as_str()).filter(|k| !matches!(*k, "step_slow" | "step_stall" | "trace_gap")).collect()
}

fn ok(answer: JoinHandle<String>) {
    let answer = answer.join().unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 "), "{answer}");
}

fn until(what: &str, done: impl Fn() -> bool) {
    let begin = Instant::now();
    while !done() {
        assert!(begin.elapsed() < LONG, "{what}");
        sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_server_that_hangs_and_one_that_has_failed() {
    let s = server(1);
    ok(s.ask_for(SHORT));
    until("it has nothing to do", || s.engine.health() == Health::Ready);
    // `examine` has to know of every kind whether the engine itself writes it: only that says that it is alive.
    let text = String::from_utf8(trace(s.engine.telemetry(), &[]).bytes).unwrap();
    let kinds: BTreeSet<&str> = text.lines().filter_map(|l| l.split_once("\"kind\":\"")?.1.split('"').next()).collect();
    let of_the_engine: Vec<&str> = kinds.into_iter().filter(|k| !["finished", "submitted", "trace_parent"].contains(k)).collect();
    assert_eq!(of_the_engine, ["batch_step", "decode_step", "first_token", "prefill_chunk", "queue_wait", "restore"]);
    // Also when that is so for half a minute.
    for seconds in [0, 34] {
        let report = s.report(seconds, Reason::Asked);
        assert_eq!(wrong(&report), [""; 0]);
        assert_eq!((report.state.as_deref(), report.active, report.queued), (Some("ready"), Some(0), Some(0)));
        assert_eq!(report.serves.as_deref(), Some("tiny_fixture by the recipe w25-int4-mxfp8"));
    }

    // It hangs in one request, and another one waits.
    let both = s.ask_for_both(SHORT, SHORT);
    assert_eq!(wrong(&s.report(0, Reason::Asked)), [""; 0]);
    let report = s.report(34, Reason::Asked);
    assert_eq!(wrong(&report), ["engine_stuck"]);
    assert_eq!((report.state.as_deref(), report.active, report.queued), (Some("busy"), Some(1), Some(1)));
    let text = &report.findings[0].text;
    assert!(text.starts_with("no sign of the engine for 3") && text.ends_with(" s, and a request is active"), "{text}");
    s.gate.release();
    both.into_iter().for_each(ok);

    s.fail.store(true, SeqCst);
    let answer = s.ask_for(SHORT).join().unwrap();
    assert!(answer.starts_with("HTTP/1.1 500 "), "{answer}");
    let report = s.report(0, Reason::Fault { message: "the device does not answer".into() });
    assert_eq!(wrong(&report), ["engine_failed", "request_failed"]);
    assert_eq!(report.state.as_deref(), Some("failed"));
}

/// Two clients ask for drafts, one for two and the other for one. They take their steps in one program, and its
/// windows have rows for two.
#[test]
fn a_report_has_the_shapes_of_the_metrics() {
    let s = server(2);
    let drafts = |k: u8| format!(r#""max_tokens": 24, "ignore_eos": true, "x_mtp_k": {k}"#);
    let both = s.ask_for_both(&drafts(2), &drafts(1));
    s.gate.release();
    both.into_iter().for_each(ok);
    let by_shape = s.engine.telemetry().steps_by_shape();
    let together = by_shape.iter().find(|b| (b.streams, b.k, b.source) == (2, 2, DraftSource::Mtp)).unwrap_or_else(|| panic!("{by_shape:?}"));
    assert!(together.drafted[0] > together.drafted[1] && together.drafted[1] > 0, "two drafts for the one and one for the other: {together:?}");

    let page = http(s.addr, "GET /metrics", "");
    let labels = |l| Some(str::strip_prefix(l, "sparkplug_decode_step_by_shape_seconds_count{")?.split_once('}')?.0.to_string());
    let of_the_metrics: BTreeSet<String> = page.lines().filter_map(labels).collect();
    let steps = s.report(0, Reason::Asked).steps;
    let of_the_report: BTreeSet<String> = steps.iter().map(|r| format!("streams=\"{}\",k=\"{}\",source=\"{}\"", r.streams, r.k, r.source)).collect();
    assert_eq!(of_the_report, of_the_metrics);
}

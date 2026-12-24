//! The hook for panics, set as a program sets it that serves: the engine counts its own panics, and the hook tells its
//! telemetry of the others. A handler that panics is then one panic in `/metrics` and one in a bundle, wherever in the
//! server it ran. A damaged picture that stops its decoder is none. The hook belongs to the whole process, so this file
//! has one test.
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::Duration;

use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, HeadConfig, RouterConfig};
use sparkplug_core::ids::TokenId;
use sparkplug_core::reference::vision::VisionEncoderWeights;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::PanicSite;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig, StreamDecoder, Tokenizer};
use sparkplug_diag::{count_panics, panics, Where};
use sparkplug_format::fixture::vision;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_server::{AppState, ServerConfig};

/// Pictures as `data:` URLs: a PNG file of a pixel, and two files whose decoders panic, in any build. The PNG file has a
/// palette of four bytes, where a colour is three, and the JPEG file more samples of a colour than of the others.
const GOOD: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAMAAAAoyzS7AAAAA1BMVEUBAgMNh2TVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==";
const DAMAGED: [&str; 2] = ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAMAAAAoyzS7AAAABFBMVEUBAgMEI9uKqwAAAApJREFUeJxjYAAAAAIAAUivpHEAAAAASUVORK5CYII=", "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQABADASIAAhEBAxgB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5e8I/CT7n7n9K9s8IfCT7n7n9K9o8IfCThP3P6V7Z4Q+EnKfuf0p51xnv7weGPiD/AA/f7H//2Q=="];

/// The model's tokenizer with two bugs: it panics over a prompt with `BUG` in it, and over every answer while `answers`
/// is set.
struct Trap {
    tok: Tekken,
    answers: Arc<AtomicBool>,
}

struct TrapStream(Box<dyn StreamDecoder>, Arc<AtomicBool>);

impl StreamDecoder for TrapStream {
    fn push(&mut self, id: TokenId) -> String {
        assert!(!self.1.load(SeqCst), "a bug in the reading of an answer");
        self.0.push(id)
    }
    fn finish(&mut self) -> String {
        self.0.finish()
    }
}

impl Tokenizer for Trap {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        assert!(!text.contains("BUG"), "a bug in the reading of a prompt");
        self.tok.encode(text, out)
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.tok.special(name)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        Box::new(TrapStream(self.tok.decode_stream(), self.answers.clone()))
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.tok.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.tok.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.tok.token_bytes(id)
    }
}

/// One request on a connection of its own, and all that comes back.
fn http(addr: SocketAddr, what: &str, body: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let head = format!("{what} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all((head + body).as_bytes()).unwrap();
    let mut answer = String::new();
    s.read_to_string(&mut answer).unwrap();
    answer
}

#[test]
fn a_handler_that_panics_is_one_panic_in_the_metrics_and_in_a_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let (_, artifact) = vision::build_artifact(dir.path(), 7, true).unwrap();
    let weights = Arc::new(MemStore::from_bytes(&std::fs::read(artifact.output).unwrap()).unwrap());
    let tok = Tekken::from_store(weights.as_ref()).unwrap();
    let arch = sparkplug_models::arch_from_store(weights.as_ref(), &RouterConfig::default()).unwrap();
    let mut backend = ReferenceBackend::new();
    backend.open_pictures(vision::config(), VisionEncoderWeights::synthetic(&vision::config(), 5), 256).unwrap();
    let pool = PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let head = HeadConfig { screen: false, ..Default::default() };
    let cfg = EngineConfig { max_context: 1024, max_concurrency: 2, queue_capacity: 8, default_k: 0, head, ..Default::default() };
    let engine = Arc::new(Engine::open(cfg, EngineParts { arch, weights, backend: Box::new(backend), pool: Box::new(pool) }).unwrap());

    // What the start of a server does, once. The engine counts its own panics, so its place is left out.
    let telemetry = engine.telemetry().clone();
    count_panics(move |place| match place {
        Where::Engine => {}
        Where::Http => telemetry.panicked(PanicSite::Http),
        Where::Background => telemetry.panicked(PanicSite::Background),
    });

    let answers = Arc::new(AtomicBool::new(false));
    let state = AppState::new(engine.clone(), Arc::new(Trap { tok, answers: answers.clone() }), ServerConfig::default());
    // As `sparkplug serve` builds it: the threads have the names that tokio gives them. Bodies that are read on a thread
    // of their own, as those with pictures are, all have the same one here.
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).max_blocking_threads(1).enable_all().build().unwrap();
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    runtime.spawn(sparkplug_server::serve(listener, state, std::future::pending()));

    let ask_about = |content: &str, more: &str| {
        let body =
            format!(r#"{{"model": "nemochonk-nano", "messages": [{{"role": "user", "content": {content}}}], "temperature": 0, "max_tokens": 24{more}}}"#);
        http(addr, "POST /v1/chat/completions", &body)
    };
    let ask = |content: &str, more: &str| ask_about(&format!("{content:?}"), more);
    let show = |picture: &str, text: &str| {
        ask_about(&format!(r#"[{{"type": "image_url", "image_url": {{"url": "{picture}"}}}}, {{"type": "text", "text": "{text}"}}]"#), "")
    };
    let counted = |n: u64| {
        let page = http(addr, "GET /metrics", "");
        for (place, count) in [("engine", 0), ("http", n), ("background", 0)] {
            let line = format!("\nsparkplug_panics_total{{where=\"{place}\"}} {count}\n");
            assert!(page.contains(&line), "{line} after {n}:\n{page}");
        }
        let p = panics();
        assert_eq!((p.engine, p.http, p.background, p.last.len() as u64), (0, n, 0, n));
        assert!(p.last.iter().all(|note| note.place == Where::Http && note.thread.starts_with("tokio-")), "{:?}", p.last);
    };
    let is_a_bug = |answer: &str, status: &str| {
        assert!(answer.starts_with(&format!("HTTP/1.1 {status}")), "{answer}");
        assert!(answer.contains("\"internal_error\"") && !answer.contains("a bug in the reading"), "{answer}");
    };
    counted(0);
    // In the handler, on a worker of the runtime.
    is_a_bug(&ask("BUG", ""), "500 ");
    counted(1);
    // A body this large is read on a thread of its own.
    let long = format!(r#", "user": "{}""#, "x".repeat(20 << 10));
    is_a_bug(&ask("BUG", &long), "500 ");
    counted(2);
    // In the task that writes a stream, whose handler has answered long before.
    answers.store(true, SeqCst);
    let stream = ask("hi", r#", "stream": true"#);
    is_a_bug(&stream, "200 ");
    assert!(!stream.contains("[DONE]"), "{stream}");
    counted(3);
    // And in a handler that waits for the whole answer.
    is_a_bug(&ask("hi", ""), "500 ");
    counted(4);
    // Each of them cost its own request and nobody else's.
    answers.store(false, SeqCst);
    assert!(ask("hi", "").starts_with("HTTP/1.1 200 "));
    counted(4);
    let page = http(addr, "GET /metrics", "");
    assert!(page.contains("\nsparkplug_requests_total{outcome=\"failed\"} 2\n"), "the two that the engine had begun:\n{page}");

    // A file that stops its decoder is the client's mistake, however often it comes: more often than there are places for
    // bodies that are read apart.
    for damaged in DAMAGED.iter().cycle().take(10) {
        let answer = show(damaged, "hi");
        assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("its file is damaged"), "{answer}");
    }
    counted(4);
    // Nothing of them stays: the next picture is read, and a bug behind its decoder, on the same thread, is a bug.
    assert!(show(GOOD, "hi").starts_with("HTTP/1.1 200 "));
    counted(4);
    is_a_bug(&show(GOOD, "BUG"), "500 ");
    counted(5);
    is_a_bug(&ask("BUG", &long), "500 ");
    counted(6);
}

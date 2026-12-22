//! All of it together, in the order in which a server does it. This is the example for whoever wires it up.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::telemetry::{Mode, SpanKind, Telemetry};
use sparkplug_diag::{count_panics, examine, fault, host_parts, part, read, trace, Meta, Part, Reason, Redactor, Shelf, Where};

/// `CLOSE_GRACE` of a server: so long its connections have to close after a fault, and the bundle is written
/// beside that. There it is 2 s. The disk of a machine that runs tests may be busy.
const CLOSE_GRACE: Duration = Duration::from_secs(30);

#[tokio::test]
async fn a_server_whose_engine_fails_leaves_a_bundle() {
    // At the start, once. This runs within the panic: it counts, and neither waits nor panics. Where the engine counts
    // its own panics, a server leaves them out here.
    static OF_THE_ENGINE: AtomicU64 = AtomicU64::new(0);
    count_panics(|place| {
        if place == Where::Engine {
            OF_THE_ENGINE.fetch_add(1, Relaxed);
        }
    });
    // It knows its variables and its arguments. A key that came from a file it has to be told.
    let redactor = Redactor::of_this_process().secret("key-from-a-file");
    let state = tempfile::tempdir().unwrap();
    // `Shelf::default_dir()`, or what `--bundle-dir` says.
    let shelf = Shelf::new(state.path().join("bundles"));

    let tel = Arc::new(Telemetry::default());
    tel.span(SpanKind::PrefillChunk, Mode::Speculative, 1, 0, Instant::now(), Duration::from_millis(70), [0, 64, 0, 0]);
    let engine = std::thread::Builder::new().name("sparkplug-engine".into()).spawn(|| panic!("the slot table is broken")).unwrap();
    assert!(engine.join().is_err());

    // `engine.failed()` has given this.
    let error = "engine thread panicked with key-from-a-file".to_string();
    let deadline = Instant::now() + CLOSE_GRACE;
    // Not on a thread of the runtime: it waits. With `tokio::join!` it goes on while the connections close.
    let bundle = tokio::task::spawn_blocking(move || {
        let mut metrics = String::new();
        tel.render_prometheus(&mut metrics);
        let mut parts = host_parts();
        parts.push(Part { path: part::METRICS, bytes: metrics.into() });
        parts.push(Part { path: part::CONFIG, bytes: r#"{"port": 8080, "api_key": "key-from-a-file"}"#.into() });
        parts.push(fault(&error, &tel));
        // The trace comes last, and the time right after it.
        parts.push(trace(&tel, &[("runtime_profile", "balanced")]));
        let meta = Meta::now(Reason::Fault { message: error }, env!("CARGO_PKG_VERSION"), "6d795e7");
        shelf.put(parts, &meta, &redactor, deadline)
    });
    let path = bundle.await.unwrap().expect("the log says why there is none");

    // What `sparkplug doctor --bundle FILE` does with it.
    let bytes = std::fs::read(&path).unwrap();
    assert!(!bytes.windows(15).any(|w| w == b"key-from-a-file"));
    let findings = examine(&read(&bytes[..]).unwrap());
    assert_eq!((findings[0].kind.as_str(), findings[0].text.as_str()), ("engine_failed", "the engine failed: engine thread panicked with set"));
    // This machine may have something to say as well, such as that its memory is low.
    let panic = &findings.iter().find(|f| f.kind == "panic").unwrap().text;
    let start = "1 panic: 1 in the engine, 0 in handlers, 0 in the background; the last one at crates/sparkplug-diag/tests/after_a_fault.rs:";
    assert!(panic.starts_with(start) && panic.ends_with(" in sparkplug-engine: the slot table is broken"), "{panic}");
    assert_eq!(OF_THE_ENGINE.load(Relaxed), 1);
}

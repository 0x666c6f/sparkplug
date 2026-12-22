//! The structured JSONL flight recorder (`--trace-out FILE`, ADR-007): a reader thread drains the
//! span ring and the request-record channel every few milliseconds and appends one JSON object
//! per line. The engine thread never formats, writes or waits.
//!
//! A reader ignores what it does not know, a line's `type` as well as a span's `kind` or field: later
//! versions add some, and the header's `version` stays.
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use super::{span_json, RequestRecord, Telemetry};

/// How often the recorder drains the ring.
const POLL: Duration = Duration::from_millis(2);

/// A running flight recorder. `finish` drains everything and returns the number of lines written.
pub struct FlightRecorder {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<io::Result<u64>>>,
}

impl FlightRecorder {
    /// Creates (truncates) `path`, writes the header line and starts draining `tel`. Records
    /// already in the ring are included. One recorder per engine.
    pub fn start(tel: Arc<Telemetry>, path: &Path) -> io::Result<FlightRecorder> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        let (tx, rx) = mpsc::channel();
        if !tel.attach(tx) {
            return Err(io::Error::other("a flight recorder is already attached to this engine"));
        }
        // The runtime profile labels the whole file: every span that follows ran under it (ADR-011).
        let profile = match tel.runtime_profile() {
            Some(p) => format!(",\"runtime_profile\":\"{}\",\"runtime_profile_requested\":\"{}\"", p.resolved.name(), p.requested.name()),
            None => String::new(),
        };
        writeln!(
            w,
            "{{\"type\":\"meta\",\"version\":1,\"clock\":\"us\",\"epoch_unix_us\":{},\"sparkplug\":\"{}\",\"telemetry_enabled\":{}{profile}}}",
            tel.epoch_unix_us(),
            env!("CARGO_PKG_VERSION"),
            tel.enabled()
        )?;
        let stop = Arc::new(AtomicBool::new(false));
        let s2 = stop.clone();
        let thread = std::thread::Builder::new().name("sparkplug-trace".into()).spawn(move || drain_loop(&tel, &rx, &mut w, &s2))?;
        Ok(FlightRecorder { stop, thread: Some(thread) })
    }

    /// Stops after a final drain; returns the lines written (header and trailer included).
    pub fn finish(mut self) -> io::Result<u64> {
        self.stop.store(true, Ordering::SeqCst);
        match self.thread.take() {
            Some(t) => t.join().map_err(|_| io::Error::other("the trace thread panicked"))?,
            None => Ok(0),
        }
    }
}

impl Drop for FlightRecorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn drain_loop(tel: &Telemetry, rx: &Receiver<RequestRecord>, w: &mut BufWriter<File>, stop: &AtomicBool) -> io::Result<u64> {
    let (mut cursor, mut lines, mut lost) = (0u64, 1u64, 0u64);
    let mut spans = Vec::with_capacity(4096);
    loop {
        // Read the flag first: everything pushed before `finish` was called is then drained below.
        let last = stop.load(Ordering::SeqCst);
        spans.clear();
        lost += tel.ring.read_from(&mut cursor, &mut spans);
        for s in &spans {
            writeln!(w, "{}", span_json(s))?;
            lines += 1;
        }
        while let Ok(r) = rx.try_recv() {
            writeln!(w, "{}", r.to_json())?;
            lines += 1;
        }
        if last {
            writeln!(w, "{{\"type\":\"end\",\"spans\":{},\"lost\":{lost},\"records_dropped\":{}}}", tel.ring.written(), tel.records_dropped())?;
            w.flush()?;
            return Ok(lines + 1);
        }
        w.flush()?;
        std::thread::sleep(POLL);
    }
}

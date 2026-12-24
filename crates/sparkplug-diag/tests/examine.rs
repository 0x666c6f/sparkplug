//! What is wrong is named, and nothing else is.
mod common;

use std::time::{Duration, Instant};

use common::{computed_ms, meta, Random};
use serde_json::{json, Value};
use sparkplug_core::telemetry::{DraftSource, Mode, Span, SpanKind, StepShapeWord, Telemetry};
use sparkplug_diag::{examine, fault, part, read, trace, write, Bundle, Finding, Meta, Part, Reason, Redactor, Report, Severity, StepRow};

const MS: u64 = 1000;
const SECOND: u64 = 1_000_000;

/// A server at a moment: its files, and a trace of two minutes that ends now.
struct Server {
    reason: Reason,
    snapshot: Option<Value>,
    doctor: Value,
    metrics: String,
    meminfo: String,
    /// Other files.
    others: Vec<Part>,
    tel: Telemetry,
    /// Lines of the trace that this telemetry cannot write yet.
    more: String,
    /// The end of the last span.
    now_us: u64,
    /// From there to the bundle.
    later_us: u64,
    fault: Option<String>,
}

/// One that is well: it computes for a request, step after step.
fn healthy() -> Server {
    let mut s = Server {
        reason: Reason::Asked,
        snapshot: Some(serde_json::from_str(include_str!("data/snapshot.json")).unwrap()),
        doctor: serde_json::from_str(include_str!("data/doctor.json")).unwrap(),
        metrics: "sparkplug_engine_state{state=\"busy\"} 1\nsparkplug_active_requests 2\nsparkplug_requests_total{outcome=\"failed\"} 0\n".into(),
        meminfo: "MemTotal:       127533224 kB\nMemFree:         9000000 kB\nMemAvailable:   64160156 kB\n".into(),
        others: vec![],
        tel: Telemetry::default(),
        more: String::new(),
        now_us: 60 * SECOND,
        later_us: 30 * MS,
        fault: None,
    };
    s.span(812, SpanKind::QueueWait, 100, [500, 0, 0, 0]);
    s.span(812, SpanKind::PrefillChunk, 1_500 * MS, [0, 8192, 0, 0]);
    s.steps(1, 6000, |i| 18_000 + i * 7 % 900);
    s.steps(2, 600, |i| 25_000 + i * 11 % 1500);
    s
}

impl Server {
    fn span(&mut self, request: u64, kind: SpanKind, dur_us: u64, args: [u64; 4]) {
        self.tel.ring.push(&Span { kind, mode: 1, slot: 0, request, start_us: self.now_us, dur_us, args });
        self.now_us += dur_us + 20;
    }

    /// What a handler notes of a request that belongs to a trace of its caller, before the queue has taken it.
    fn noted(&mut self, request: u64, at: u64) {
        let line = json!({"type": "span", "kind": "trace_parent", "t_us": at, "dur_us": 0, "request": request, "slot": 0});
        self.more += &format!("{line}\n");
    }

    /// The first and the last span of a request, which the live page needs. The first one is written by a
    /// handler, and so is the last one of a request that never ran.
    fn came(&mut self, request: u64, at: u64) {
        self.noted(request, at);
        let line = json!({"type": "span", "kind": "submitted", "t_us": at, "dur_us": 0, "request": request, "slot": 0, "prompt_tokens": 900, "stream": 1});
        self.more += &format!("{line}\n");
    }
    fn went(&mut self, request: u64, came: u64, at: u64, finish: &str) {
        let line = json!({"type": "span", "kind": "finished", "t_us": came, "dur_us": at - came, "request": request, "slot": 0, "finish": finish});
        self.more += &format!("{line}\n");
    }

    /// `n` steps of 812 and, with two streams, of 813. The last argument says that the MTP drafter proposed.
    fn steps(&mut self, streams: u8, n: u64, us: impl Fn(u64) -> u64) {
        for i in 0..n {
            let shape = StepShapeWord { batch: streams, graph_batch: streams, k: 2, rows: 3, n_emit: 2, n_acc: 1 }.pack();
            for slot in 0..streams as u32 {
                let (request, start_us) = (812 + slot as u64, self.now_us);
                self.tel.ring.push(&Span { kind: SpanKind::DecodeStep, mode: 1, slot, request, start_us, dur_us: us(i), args: [500 + 2 * i, shape, 900, 1] });
            }
            self.now_us += us(i) + 40;
        }
    }

    /// One program for several streams: how many drafts each has of its own, and from whom. The windows have rows for
    /// the most of them. Of a stream's drafts the first is right, and no other.
    fn program(&mut self, own: &[(u8, DraftSource)], dur_us: u64) {
        let (streams, most) = (own.len() as u8, own.iter().map(|o| o.0).max().unwrap());
        for (slot, &(k, source)) in own.iter().enumerate() {
            let n_acc = k.min(1);
            let shape = StepShapeWord { batch: streams, graph_batch: streams, k, rows: 1 + most, n_emit: 1 + n_acc, n_acc }.pack();
            let (request, slot, start_us) = (812 + slot as u64, slot as u32, self.now_us);
            self.tel.ring.push(&Span { kind: SpanKind::DecodeStep, mode: 1, slot, request, start_us, dur_us, args: [500, shape, 900, source as u64] });
        }
        self.now_us += dur_us + 40;
    }

    fn set(&mut self, path: &str, value: Value) {
        *self.snapshot.as_mut().unwrap().pointer_mut(path).unwrap_or_else(|| panic!("{path}")) = value;
    }

    fn meta(&self) -> Meta {
        let created_unix_ms = (self.tel.epoch_unix_us() + self.now_us + self.later_us) / 1000;
        Meta { created_unix_ms, ..meta(self.reason.clone()) }
    }

    /// How many requests the engine works on, as the snapshot and the metrics say.
    fn active(&mut self, n: u64) {
        self.set("/frame/load/active", json!(n));
        self.metrics = self.metrics.replace("active_requests 2", &format!("active_requests {n}"));
    }

    /// The state of the engine, where both say it.
    fn state(&mut self, state: &str) {
        self.set("/frame/state", json!(state));
        self.metrics = self.metrics.replace("busy", state);
    }

    fn parts(&self) -> Vec<Part> {
        let mut trace = trace(&self.tel, &[]);
        let last_line = trace.bytes[..trace.bytes.len() - 1].iter().rposition(|b| *b == b'\n').unwrap() + 1;
        trace.bytes.splice(last_line..last_line, self.more.bytes());
        let mut parts = vec![
            Part { path: part::DOCTOR, bytes: self.doctor.to_string().into() },
            Part { path: part::METRICS, bytes: self.metrics.clone().into() },
            Part { path: part::MEMINFO, bytes: self.meminfo.clone().into() },
            trace,
        ];
        parts.extend(self.snapshot.as_ref().map(|s| Part { path: part::SNAPSHOT, bytes: s.to_string().into() }));
        parts.extend(self.fault.as_ref().map(|error| fault(error, &self.tel)));
        parts.extend(self.others.iter().cloned());
        parts
    }

    fn bundle(&self) -> Bundle {
        let mut out = vec![];
        write(&self.parts(), &self.meta(), &Redactor::new(), &mut out).unwrap();
        read(&out[..]).unwrap()
    }

    fn findings(&self) -> Vec<Finding> {
        examine(&self.bundle())
    }

    /// The only finding.
    #[track_caller]
    fn finding(&self, kind: &str, severity: Severity) -> Finding {
        let mut all = self.findings();
        assert_eq!(all.iter().map(|f| (f.kind.as_str(), f.severity)).collect::<Vec<_>>(), [(kind, severity)], "{all:#?}");
        all.remove(0)
    }
}

#[test]
fn a_healthy_server_has_no_findings() {
    assert_eq!(healthy().findings(), []);
    // Nor one that knows less of itself, or has just started.
    let mut s = healthy();
    s.snapshot = None;
    assert_eq!(s.findings(), []);
    s.tel = Telemetry::default();
    assert_eq!(s.findings(), []);
    let empty = Server { doctor: json!({}), metrics: String::new(), meminfo: String::new(), ..s };
    assert_eq!(empty.findings(), []);
    // Nor one whose trace has lost its first line: it does not say when that was.
    let mut parts = healthy().parts();
    let trace = parts.iter_mut().find(|p| p.path == part::TRACE).unwrap();
    let first = trace.bytes.iter().position(|b| *b == b'\n').unwrap();
    trace.bytes.drain(..=first);
    assert_eq!(examine(&read(&common::packed(&parts)[..]).unwrap()), []);
}

/// The sample with which all of these begin is what a live page sends: the same names, and no other.
#[test]
fn the_sample_is_a_snapshot_of_the_live_page() {
    let text = include_str!("data/snapshot.json");
    let snapshot: sparkplug_live::schema::Snapshot = serde_json::from_str(text).unwrap();
    assert_eq!(serde_json::to_value(snapshot).unwrap(), serde_json::from_str::<Value>(text).unwrap());
}

#[test]
fn an_engine_that_failed() {
    let mut s = healthy();
    s.reason = Reason::Fault { message: "K05: the device does not answer".into() };
    s.fault = Some("K05: the device does not answer".into());
    s.state("failed");
    let f = s.finding("engine_failed", Severity::Critical);
    assert_eq!(f.text, "the engine failed: K05: the device does not answer");
    assert_eq!(f.advice.as_deref(), Some("fault.json has the last spans before it"));
    // By the state alone.
    s = healthy();
    s.state("failed");
    assert_eq!(s.finding("engine_failed", Severity::Critical).text, "the engine has failed and answers no request any more");
    // The snapshot is from a second before.
    s = healthy();
    s.metrics = "sparkplug_engine_state{state=\"busy\"} 0\nsparkplug_engine_state{state=\"failed\"} 1\n".into();
    s.finding("engine_failed", Severity::Critical);
    assert_eq!(Report::of(&s.bundle()).state.as_deref(), Some("failed"));
    s.snapshot = None;
    s.finding("engine_failed", Severity::Critical);
    s = healthy();
    s.metrics = String::new();
    s.set("/frame/state", json!("failed"));
    s.finding("engine_failed", Severity::Critical);
    // A wrong answer ends the server, and a moment before that it is still busy.
    s = healthy();
    s.metrics += "sparkplug_self_checks_total{result=\"passed\"} 7\nsparkplug_self_checks_total{result=\"wrong\"} 1\n";
    let wrong = "the engine has failed: it gave a wrong answer to a self-check";
    assert_eq!(s.finding("engine_failed", Severity::Critical).text, wrong);
    s.state("failed");
    assert_eq!(s.finding("engine_failed", Severity::Critical).text, wrong);
    // The error names the prompt.
    s.reason = Reason::Fault { message: "self-check: the answer to `capital` is wrong".into() };
    assert_eq!(s.finding("engine_failed", Severity::Critical).text, "the engine failed: self-check: the answer to `capital` is wrong");
}

#[test]
fn an_engine_that_is_stuck() {
    let mut s = healthy();
    s.later_us = 34 * SECOND;
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for 34.0 s, and 2 requests are active");
    // Requests that come in meanwhile are no sign of the engine, nor is one that is given up.
    let hangs = s.now_us;
    s.came(900, hangs + 8 * SECOND);
    s.came(901, hangs + 20 * SECOND);
    s.went(901, hangs + 20 * SECOND, hangs + 29 * SECOND, "cancelled");
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for 34.0 s, and 2 requests are active");
    // A server without the live page has no snapshot.
    s.snapshot = None;
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for 34.0 s, and 2 requests are active");
    // It had nothing to do when that began. Then somebody waits since the first one came.
    s.metrics = s.metrics.replace("active_requests 2", "active_requests 0");
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for 26.0 s, and a request is waiting");
    s.later_us = 17 * SECOND;
    assert_eq!(s.findings(), []);
    // It was stuck, and then went on.
    let text = "no sign of the engine for 12.0 s while a request was open; then it went on";
    s = healthy();
    s.now_us += 12 * SECOND;
    s.steps(1, 5, |_| 18_300);
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, text);
    // In a pass: then its span covers all of that time.
    s = healthy();
    s.span(900, SpanKind::PrefillChunk, 12 * SECOND, [0, 8192, 0, 0]);
    s.steps(1, 5, |_| 18_300);
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, text);
    s = healthy();
    s.steps(1, 1, |_| 12 * SECOND);
    s.steps(1, 5, |_| 18_300);
    let found: Vec<(String, String)> = s.findings().into_iter().map(|f| (f.kind, f.text)).collect();
    let stall = "1 step took more than three times as long as usual: 12.0 s with 1 stream, K = 2, where 18.4 ms is usual";
    assert_eq!(found, [("engine_stuck".into(), text.into()), ("step_stall".to_string(), stall.to_string())]);
}

/// Whoever asks a server that hangs is refused and asks again. Two lines each, and the ring has nothing else any more.
#[test]
fn an_engine_that_is_stuck_behind_requests_that_were_refused() {
    let refused = |s: &mut Server, seconds: u64| {
        s.tel = Telemetry::default();
        for i in 0..=100 {
            let at = s.now_us + i * seconds * SECOND / 100;
            s.came(5000 + i, at);
            s.went(5000 + i, at, at, "rejected");
        }
        s.now_us += seconds * SECOND;
    };
    let mut s = healthy();
    refused(&mut s, 100);
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for at least 100.0 s, and 2 requests are active");
    s.active(0);
    s.metrics += "sparkplug_queue_depth 3\n";
    assert_eq!(s.finding("engine_stuck", Severity::Critical).text, "no sign of the engine for at least 100.0 s, and 3 requests are waiting");
    // Nobody waits.
    s.metrics = s.metrics.replace("queue_depth 3", "queue_depth 0");
    assert_eq!(s.findings(), []);
    // Many came at once, and what is left goes back for less than a pass may take.
    s = healthy();
    refused(&mut s, 2);
    assert_eq!(s.findings(), []);
}

#[test]
fn an_engine_that_has_nothing_to_do_or_much_is_not_stuck() {
    let mut s = healthy();
    s.active(0);
    s.later_us = 34 * SECOND;
    assert_eq!(s.findings(), []);
    // The queue was full for a request, and only the note about its trace is left.
    s.noted(899, s.now_us + SECOND);
    assert_eq!(s.findings(), []);
    // A pass over a long prompt takes a while.
    s = healthy();
    s.later_us = 3 * SECOND;
    assert_eq!(s.findings(), []);
    // Also when it is the first thing to do for five minutes.
    s.now_us += 300 * SECOND;
    s.span(900, SpanKind::QueueWait, 100, [8192, 0, 0, 0]);
    s.active(1);
    assert_eq!(s.findings(), []);
}

#[test]
fn a_gap_in_the_trace() {
    let mut s = healthy();
    s.now_us += 2500 * MS;
    s.steps(1, 5, |_| 18_300);
    assert_eq!(s.finding("trace_gap", Severity::Warning).text, "the trace has no span for 2.5 s while a request was open");
    // The last span of a request goes from its beginning to its end, and hides nothing.
    s.went(812, 60 * SECOND, s.now_us, "stop");
    assert_eq!(s.finding("trace_gap", Severity::Warning).text, "the trace has no span for 2.5 s while a request was open");
    // Between two requests there is nothing to do.
    s = healthy();
    s.now_us += 2500 * MS;
    s.span(900, SpanKind::PrefillChunk, 70 * MS, [0, 64, 0, 0]);
    assert_eq!(s.findings(), []);
    // Unless the second one was there already.
    s.came(900, s.now_us - 1600 * MS);
    assert_eq!(s.finding("trace_gap", Severity::Warning).text, "the trace has no span for 1.5 s while a request was open");
}

#[test]
fn steps_that_became_slow() {
    let mut s = healthy();
    s.steps(1, 1500, |_| 24_000);
    let text = s.finding("step_slow", Severity::Warning).text;
    let (start, rest) = text.split_once(" s of the last 2 min: a median of 24.0 ms, against 18.").unwrap_or_else(|| panic!("{text}"));
    assert!(rest.ends_with(" ms at their best"), "{text}");
    // 1,500 steps take 36 s. The window in which they begin has others too.
    let lasted: f64 = start.strip_prefix("steps with 1 stream, K = 2 were slow for ").unwrap().parse().unwrap();
    assert!((30.0..45.0).contains(&lasted), "{text}");
    // As much as this comes from the mix of prompts, with several streams.
    s = healthy();
    s.steps(2, 1500, |_| 30_000);
    assert_eq!(s.findings(), []);
    // The best one was before the trace begins, and only the snapshot has it.
    s = healthy();
    s.set("/frame/latency/steps/1/best_p50_us", json!(15_000));
    assert!(s.finding("step_slow", Severity::Warning).text.contains(", against 15.0 ms at their best"));
}

#[test]
fn a_step_goes_by_who_drafted_for_it() {
    for source in DraftSource::ALL {
        let mut s = healthy();
        let shape = StepShapeWord { batch: 4, graph_batch: 4, k: 2, rows: 3, n_emit: 2, n_acc: 1 }.pack();
        s.span(812, SpanKind::DecodeStep, 33_000, [500, shape, 900, source as u64]);
        let steps = Report::of(&s.bundle()).steps;
        assert_eq!(steps.iter().filter(|r| r.streams == 4).map(|r| r.source).collect::<Vec<_>>(), [source.name()]);
    }
}

/// A stream may have fewer drafts than the windows of its program have rows for, or none. Its step takes as long as
/// those of the others.
#[test]
fn a_step_goes_by_the_windows_of_its_program() {
    let of_four = |s: &Server| {
        let steps = Report::of(&s.bundle()).steps.into_iter().filter(|r| r.streams == 4);
        steps.map(|r| (r.k, r.source, r.steps, r.tokens_per_step, r.acceptance)).collect::<Vec<_>>()
    };
    let mut s = healthy();
    (0..100).for_each(|_| s.program(&[(0, DraftSource::None), (1, DraftSource::Mtp), (2, DraftSource::Mtp), (1, DraftSource::Lookup)], 31_000));
    // Whoever has no drafts has none that were wrong.
    assert_eq!(of_four(&s), [(2, "lookup", 100, 2.0, Some(1.0)), (2, "mtp", 100, 2.0, Some(2.0 / 3.0)), (2, "none", 100, 1.0, None)]);

    // An older trace does not say from whom they are. Without a drafter there are as many of the host as there are rows for.
    s = healthy();
    for (k, rows, n_acc) in [(1, 3, 1), (0, 5, 3), (0, 1, 0)] {
        let line = json!({"type": "span", "kind": "decode_step", "t_us": s.now_us, "dur_us": 31_000, "request": 812, "slot": 0,
                          "batch": 4, "graph_batch": 4, "k": k, "rows": rows, "n_emit": 1 + n_acc, "n_acc": n_acc});
        s.more += &format!("{line}\n");
        s.now_us += 31_040;
    }
    assert_eq!(of_four(&s), [(0, "none", 1, 1.0, None), (2, "mtp", 1, 2.0, Some(1.0)), (4, "lookup", 1, 4.0, Some(0.75))]);
}

/// `/metrics` counts the steps since the start of a server, and a bundle has the last ones. Whoever compares them finds
/// the same shapes in both.
#[test]
fn a_report_tells_steps_apart_as_the_metrics_do() {
    let (tel, begin, mut random) = (Telemetry::default(), Instant::now(), Random(5));
    for i in 0..2000 {
        let own: Vec<(u8, DraftSource)> = (0..1 + random.below(8))
            .map(|_| match random.below(DraftSource::ALL.len()) {
                0 => (0, DraftSource::None),
                n => (1 + random.below(7) as u8, DraftSource::ALL[n]),
            })
            .collect();
        let (streams, rows) = (own.len() as u8, 1 + own.iter().map(|o| o.0).max().unwrap());
        let (start, took) = (begin + i * Duration::from_millis(40), Duration::from_millis(30));
        for (slot, &(k, source)) in own.iter().enumerate() {
            // A token may also match in a row that the stream had no draft for. That counts for nobody.
            let n_acc = random.below(rows as usize) as u8;
            let shape = StepShapeWord { batch: streams, graph_batch: streams, k, rows, n_emit: 1 + n_acc, n_acc };
            tel.step_from(source, Mode::Speculative, slot as u64, slot as u32, start, took, 500, shape, 0);
        }
    }
    let mut rows = Report::of(&read(&common::packed(&[trace(&tel, &[])])[..]).unwrap()).steps;
    for s in tel.steps_by_shape() {
        let same = |r: &StepRow| (r.streams as usize, r.k as usize, r.source) == (s.streams, s.k, s.source.name());
        let row = rows.remove(rows.iter().position(same).unwrap_or_else(|| panic!("the report has no {s:?}")));
        let [drafted, accepted] = [s.drafted, s.accepted].map(|by_position| by_position.iter().sum::<u64>() as f64);
        assert_eq!(row.acceptance, (drafted > 0.0).then(|| accepted / drafted), "{row:?}");
    }
    assert_eq!(rows, [], "the metrics have none of these");
}

/// By the table that the engine plans with, four streams take 22 ms for a step without drafts, and 33 ms for one with
/// rows for two.
#[test]
fn a_stream_is_not_slow_because_others_have_drafts() {
    let mut s = healthy();
    let mut own = [(0, DraftSource::None); 4];
    (0..600).for_each(|_| s.program(&own, 22_000));
    own[3] = (2, DraftSource::Mtp);
    (0..600).for_each(|_| s.program(&own, 33_000));
    assert_eq!(s.findings(), []);
    // Now all four are.
    (0..600).for_each(|_| s.program(&own, 50_000));
    let text = s.finding("step_slow", Severity::Warning).text;
    assert!(text.starts_with("steps with 4 streams, K = 2 were slow for "), "{text}");
    assert!(text.ends_with(": a median of 50.0 ms, against 33.0 ms at their best"), "{text}");
}

#[test]
fn a_step_that_stalled() {
    let mut s = healthy();
    s.steps(1, 1, |_| 71_000);
    assert_eq!(
        s.finding("step_stall", Severity::Info).text,
        "1 step took more than three times as long as usual: 71.0 ms with 1 stream, K = 2, where 18.4 ms is usual"
    );
    s.steps(1, 1, |_| 62_000);
    assert_eq!(
        s.finding("step_stall", Severity::Info).text,
        "2 steps took more than three times as long as usual: the longest 71.0 ms with 1 stream, K = 2, where 18.4 ms is usual"
    );
    // However many kinds of drafts were in it, it is one step.
    s = healthy();
    let own = [(0, DraftSource::None), (1, DraftSource::Mtp), (2, DraftSource::Lookup)];
    (0..100).for_each(|_| s.program(&own, 28_000));
    s.program(&own, 95_000);
    assert_eq!(
        s.finding("step_stall", Severity::Info).text,
        "1 step took more than three times as long as usual: 95.0 ms with 3 streams, K = 2 and drafts by lookup, where 28.0 ms is usual"
    );
    // The first step of a graph builds it.
    s = healthy();
    s.steps(4, 1, |_| 500_000);
    s.steps(4, 100, |_| 33_000);
    assert_eq!(s.findings(), []);
}

#[test]
fn what_the_snapshot_and_the_metrics_say() {
    let mut s = healthy();
    s.set("/frame/memory/available_bytes", json!(5_000_000_000u64));
    assert_eq!(s.finding("memory_low", Severity::Warning).text, "4.7 of 121.6 GiB of memory are available");
    s.set("/frame/memory/available_bytes", json!(1_000_000_000u64));
    s.set("/frame/memory/pressure_avg10", json!(23.4));
    let text = "0.9 of 121.6 GiB of memory are available, and something waited for memory 23 % of the time";
    assert_eq!(s.finding("memory_low", Severity::Critical).text, text);
    // The machine says it too.
    s = healthy();
    s.snapshot = None;
    s.meminfo = s.meminfo.replace("64160156", "4160156");
    assert_eq!(s.finding("memory_low", Severity::Warning).text, "4.0 of 121.6 GiB of memory are available");

    s = healthy();
    s.set("/frame/decode/by_source", json!({"mtp": {"drafted": 8720, "accepted": 1000}}));
    assert_eq!(s.finding("drafts_wasted", Severity::Warning).text, "11 % of 8720 drafts were accepted, and they pay above 22 %");
    s.set("/frame/decode/by_source", json!({"mtp": {"drafted": 8720, "accepted": 1000}, "forced": {"drafted": 9000, "accepted": 9000}}));
    assert_eq!(s.finding("drafts_wasted", Severity::Warning).text, "11 % of 8720 drafts were accepted, and they pay above 22 %");
    s.set("/frame/decode/by_source", json!({"mtp": {"drafted": 300, "accepted": 10}}));
    assert_eq!(s.findings(), []);

    s = healthy();
    s.set("/weights/integrity/mismatches", json!(1));
    assert_eq!(s.finding("weights_damaged", Severity::Critical).text, "1 part of weights in memory does not match its checksum");
    s = healthy();
    s.set("/frame/gpu/throttle", json!(["sw_thermal", "low_clock"]));
    assert_eq!(s.finding("gpu_throttled", Severity::Info).text, "the GPU was slowed down at that moment: sw_thermal, low_clock");
    s.set("/frame/gpu/throttle", json!(["sw_power_cap"]));
    assert_eq!(s.findings(), [], "full load reaches the power limit of many GPUs");
    s.set("/frame/gpu/throttle", json!(["sw_power_cap", "hw_thermal"]));
    assert_eq!(s.finding("gpu_throttled", Severity::Info).text, "the GPU was slowed down at that moment: hw_thermal");
    let since_unix_ms = s.meta().created_unix_ms - 8000;
    s.set("/anomalies/0", json!({"kind": "gpu_throttled", "severity": "serious", "since_unix_ms": since_unix_ms, "ended_unix_ms": null, "text": "It is hot."}));
    assert_eq!(s.finding("gpu_throttled", Severity::Serious).text, "It is hot (open for 8.0 s)");
    s = healthy();
    s.set("/frame/spans_lost", json!(40));
    let of_the_page = "40 spans came too fast for the live page: its figures leave them out";
    assert_eq!(s.finding("spans_lost", Severity::Info).text, of_the_page);
    s.metrics += "sparkplug_telemetry_records_dropped_total 3\n";
    let of_the_file = "3 finished requests did not get into the trace file, or to a collector";
    assert_eq!(s.finding("spans_lost", Severity::Info).text, format!("{of_the_page}; {of_the_file}"));
    s.snapshot = None;
    assert_eq!(s.finding("spans_lost", Severity::Info).text, of_the_file);
    s.metrics = ["accepted", "rejected", "dropped"].map(|r| format!("sparkplug_trace_export_spans_total{{result=\"{r}\"}} {}\n", r.len())).concat();
    assert_eq!(s.finding("spans_lost", Severity::Info).text, "7 spans never reached the collector; 8 spans refused by the collector");

    s = healthy();
    s.set("/series/sparkplug_head_audit_disagreements_total", json!(2.0));
    assert_eq!(s.finding("head_screen_wrong", Severity::Critical).text, "the head screen chose another token than the full head in 2 audits");
    s = healthy();
    s.set("/series/sparkplug_streams_stalled_total", json!(1.0));
    assert_eq!(s.finding("stream_stalled", Severity::Info).text, "1 stream broken off because the client did not read");
    // Without a snapshot, by the text of /metrics.
    s = healthy();
    s.snapshot = None;
    s.metrics = "sparkplug_requests_total{outcome=\"failed\"} 3\nsparkplug_panics_total{where=\"http\"} 1\n".into();
    let kinds: Vec<(String, String)> = s.findings().into_iter().map(|f| (f.kind, f.text)).collect();
    assert_eq!(
        kinds,
        [
            ("panic".into(), "1 panic: 0 in the engine, 1 in handlers, 0 in the background".into()),
            ("request_failed".to_string(), "3 requests failed".to_string()),
        ]
    );
}

/// What came of it before is a finding also when the machine has memory again.
#[test]
fn memory_that_was_too_little() {
    let mut s = healthy();
    let of_the_group =
        |events: &str| Part { path: "host/cgroup", bytes: format!("0::/system.slice/sparkplug.service\nmemory.current 34359730176\n{events}").into() };
    // A group whose weights are in the page cache is always at its limit, and gives pages back.
    s.others = vec![of_the_group("memory.max 34359738368\nmemory.events high 0\nmemory.events max 812\nmemory.events oom 0\nmemory.events oom_kill 0\n")];
    assert_eq!(s.findings(), []);
    s.others = vec![of_the_group("memory.max 34359738368\nmemory.events max 812\nmemory.events oom 3\nmemory.events oom_kill 1\n")];
    let killed = "1 program in the control group of the server killed for want of memory";
    let of_all = format!("the control group of the server ran out of memory 3 times (its limit is 32.0 GiB); {killed}; 2 requests refused for want of memory");
    s.metrics += "sparkplug_memory_refused_total 2\n";
    assert_eq!(s.finding("memory_low", Severity::Warning).text, of_all);
    // The server says that it is low now, and does not know of its group.
    let since_unix_ms = s.meta().created_unix_ms - 8000;
    s.set("/anomalies/0", json!({"kind": "memory_low", "severity": "critical", "since_unix_ms": since_unix_ms, "ended_unix_ms": null, "text": "It is low."}));
    assert_eq!(s.finding("memory_low", Severity::Critical).text, format!("It is low (open for 8.0 s); {of_all}"));
    // The machine itself had none, and there is no limit.
    s = healthy();
    s.others = vec![of_the_group("memory.max max\nmemory.events oom 0\nmemory.events oom_kill 1\n")];
    assert_eq!(s.finding("memory_low", Severity::Warning).text, killed);
    s = healthy();
    s.metrics += "sparkplug_memory_refused_total 1\n";
    assert_eq!(s.finding("memory_low", Severity::Info).text, "1 request refused for want of memory");
    s.set("/frame/memory/available_bytes", json!(1_000_000_000u64));
    let text = "0.9 of 121.6 GiB of memory are available; 1 request refused for want of memory";
    assert_eq!(s.finding("memory_low", Severity::Critical).text, text);
}

/// The kernel and `/metrics` write `nan` and `+Inf` where they have no number.
#[test]
fn what_is_no_number_is_no_finding() {
    let mut s = healthy();
    s.snapshot = None;
    let pressure = |n: &str| vec![Part { path: "host/pressure", bytes: format!("cpu some avg10=99.00\nmemory some avg10={n} avg60=0.00 total=5\n").into() }];
    for n in ["nan", "NaN", "inf", "-inf", "", "x"] {
        s.others = pressure(n);
        s.metrics = ["requests_total{outcome=\"failed\"}", "memory_refused_total", "head_audit_disagreements_total", "active_requests", "queue_depth"]
            .map(|name| format!("sparkplug_{name} {n}\nsparkplug_{name} +Inf\n"))
            .concat();
        s.later_us = 60 * SECOND;
        assert_eq!(s.findings(), [], "{n:?}");
        assert_eq!(Report::of(&s.bundle()).active, None, "{n:?}");
    }
    s.others = pressure("23.40");
    let text = "61.2 of 121.6 GiB of memory are available, and something waited for memory 23 % of the time";
    assert_eq!(s.finding("memory_low", Severity::Warning).text, text);
}

/// Zeros, negative numbers and more than a counter holds stand where nobody has measured, or somebody has written them there.
#[test]
fn a_number_that_cannot_be_is_as_good_as_none() {
    // Of memory that the server knows nothing of, the machine does. Never the total of one and what is left of the other.
    let mut s = healthy();
    s.meminfo = s.meminfo.replace("64160156", "4160156");
    let text = "4.0 of 121.6 GiB of memory are available";
    for (total, available) in
        [(json!(0), json!(0)), (json!(null), json!(5)), (json!(127_533_224_u64), json!(null)), (json!(-1), json!(-1.5)), (json!(1e300), json!(0))]
    {
        s.set("/frame/memory/total_bytes", total.clone());
        s.set("/frame/memory/available_bytes", available.clone());
        assert_eq!(s.finding("memory_low", Severity::Warning).text, text, "{total} {available}");
    }
    // Neither does. That something waited for it is still worth a word.
    s.meminfo = "MemFree:         9000000 kB\n".into();
    assert_eq!(s.findings(), []);
    s.set("/frame/memory/pressure_avg10", json!(23.4));
    assert_eq!(s.finding("memory_low", Severity::Warning).text, "something waited for memory 23 % of the time");
    s.set("/frame/memory/pressure_avg10", json!(1e18));
    assert_eq!(s.finding("memory_low", Severity::Warning).text, "something waited for memory 100 % of the time");
    // Nothing is left, and that is not less than nothing.
    s = healthy();
    s.set("/frame/memory/available_bytes", json!(-0.0));
    assert_eq!(s.finding("memory_low", Severity::Critical).text, "0.0 of 121.6 GiB of memory are available");

    s = healthy();
    for by_source in
        [json!({"mtp": {"drafted": 1e308, "accepted": 1}, "lookup": {"drafted": 1e308, "accepted": 1}}), json!({"mtp": {"drafted": 8720, "accepted": -9e9}})]
    {
        s.set("/frame/decode/by_source", by_source);
        assert!(s.findings().iter().all(|f| f.text == "0 % of 8720 drafts were accepted, and they pay above 22 %"), "{:?}", s.findings());
    }
    s = healthy();
    s.set("/frame/uptime_s", json!(-5));
    assert_eq!(Report::of(&s.bundle()).uptime_s, None);
}

/// Files of the kernel end with a line, and one that does not was cut off: 64 kB may have been 64 GB.
#[test]
fn half_a_number_is_none() {
    let mut s = healthy();
    s.snapshot = None;
    s.meminfo = "MemTotal:       127533224 kB\nMemAvailable:   64".into();
    assert_eq!(s.findings(), []);
    s.meminfo += " kB\n";
    assert_eq!(s.finding("memory_low", Severity::Critical).text, "0.0 of 121.6 GiB of memory are available");
}

/// A machine without one that NVML knows, or without any, has `null` there.
#[test]
fn a_server_without_a_gpu_is_well() {
    let mut s = healthy();
    for gpu in [json!(null), json!({}), json!({"throttle": null}), json!({"throttle": []}), json!({"throttle": [null, 5]})] {
        s.set("/frame/gpu", gpu);
        assert_eq!(s.findings(), []);
    }
    // The figures of the frame have gone as well, or all that the page knows.
    let whole = Report::of(&healthy().bundle());
    for (path, state) in [("/frame", "busy"), ("/weights", "busy"), ("/anomalies", "busy")] {
        s = healthy();
        s.set(path, json!(null));
        let report = Report::of(&s.bundle());
        assert_eq!((report.findings, report.state.as_deref(), report.steps.len()), (vec![], Some(state), whole.steps.len()), "{path}");
    }
}

#[test]
fn a_sample_may_have_its_time_behind_it_and_a_label_any_text() {
    let mut s = healthy();
    s.snapshot = None;
    let mut of = |metrics: &str| {
        s.metrics = metrics.into();
        let report = Report::of(&s.bundle());
        (report.active, report.queued, report.serves)
    };
    assert_eq!(of("sparkplug_active_requests 3 1797926400123\nsparkplug_queue_depth\t 4\n"), (Some(3), Some(4), None));
    assert_eq!(of("sparkplug_active_requests\nsparkplug_active_requests_x 3\nsparkplug_queue_depth{} 4\nsparkplug_queue_depth -4\n"), (None, None, None));
    // One name is the end of another, and a value has a quote, a comma or the name of a label in it.
    let serves = |labels: &str| {
        let mut s = healthy();
        s.snapshot = None;
        s.metrics = format!("sparkplug_build_info{{{labels}}} 1\n");
        Report::of(&s.bundle()).serves
    };
    let expected = Some("tiny by the recipe w4".to_string());
    for labels in [
        r#"arch="tiny",recipe="w4""#,
        r#"search="big",arch="tiny",of_recipe="w8",recipe="w4""#,
        r#"version="1\",arch=\"big",git_sha="\\",arch="tiny", recipe="w4",arch="big""#,
    ] {
        assert_eq!(serves(labels), expected, "{labels}");
    }
    for labels in ["", "arch", "arch=", r#"arch=""#, r#"arch="tiny"#, r#"arch="tiny","#, r#"arch="tiny",recipe="w4\""#] {
        assert_eq!(serves(labels), None, "{labels}");
    }
}

#[test]
fn requests_whose_logits_were_no_numbers() {
    let failed = |failed: u64, by_the_engine: u64, without_numbers: u64| {
        let mut s = healthy();
        s.metrics = s.metrics.replace("{outcome=\"failed\"} 0", &format!("{{outcome=\"failed\"}} {failed}"));
        s.metrics += &format!("sparkplug_device_errors_total {by_the_engine}\nsparkplug_numeric_faults_total {without_numbers}\n");
        let f = s.finding("request_failed", Severity::Serious);
        assert_eq!(f.advice.is_some_and(|a| a.contains("self-check")), without_numbers > 0);
        f.text
    };
    assert_eq!(failed(1, 1, 1), "1 request failed, because its logits were not numbers");
    assert_eq!(failed(2, 2, 2), "2 requests failed, because their logits were not numbers");
    assert_eq!(failed(3, 2, 1), "3 requests failed, 1 of them because its logits were not numbers");
    assert_eq!(failed(3, 3, 2), "3 requests failed, 2 of them because their logits were not numbers");
    // The engine has given two up, and no handler knows it yet.
    assert_eq!(failed(0, 2, 0), "2 requests failed");
}

/// The server names what it has noticed. Where that was and what to do about it is in the other files, or known here.
#[test]
fn an_open_anomaly_has_the_place_and_the_advice_too() {
    let open = |s: &mut Server, kind: &str, text: &str| {
        let since_unix_ms = s.meta().created_unix_ms - 90_000;
        s.set("/anomalies/0", json!({"kind": kind, "severity": "serious", "since_unix_ms": since_unix_ms, "ended_unix_ms": null, "text": text}));
    };
    let mut s = healthy();
    open(&mut s, "panic", "A part of the server has panicked; the log says where (1 since the start).");
    let said = "A part of the server has panicked; the log says where (1 since the start) (open for 90.0 s)";
    assert_eq!(s.finding("panic", Severity::Serious).text, said);
    let last =
        |n: u32| json!({"where": "http", "thread": "tokio-runtime-worker", "message": format!("no\u{2028}slot {n}"), "at": "crates/a.rs:1:2", "unix_ms": 5});
    let panics = json!({"engine": 0, "http": 1, "background": 0, "last": [last(1), last(2)]});
    s.others = vec![Part { path: part::FAULT, bytes: json!({"panics": panics, "spans": []}).to_string().into() }];
    let place = "; the last one at crates/a.rs:1:2 in tokio-runtime-worker: no slot 2";
    assert_eq!(s.finding("panic", Severity::Serious).text, format!("{said}{place}"));
    s.set("/anomalies/0/ended_unix_ms", json!(s.meta().created_unix_ms));
    assert_eq!(s.finding("panic", Severity::Serious).text, format!("1 panic: 0 in the engine, 1 in handlers, 0 in the background{place}"));

    s = healthy();
    s.set("/weights/integrity/mismatches", json!(1));
    let advice = s.finding("weights_damaged", Severity::Critical).advice;
    open(&mut s, "weights_damaged", "Weights do not match.");
    let f = s.finding("weights_damaged", Severity::Serious);
    assert_eq!((f.text.as_str(), &f.advice), ("Weights do not match (open for 90.0 s)", &advice));
    assert!(advice.unwrap().starts_with("restart the server"));
}

#[test]
fn requests_that_failed_and_open_anomalies() {
    let mut s = healthy();
    let recent = s.snapshot.as_mut().unwrap()["recent"].as_array_mut().unwrap();
    recent.extend([json!({"id": 811, "finish": "rejected"}), json!({"id": 810, "finish": "failed"}), json!({"id": 809, "finish": "failed"})]);
    assert_eq!(s.finding("request_failed", Severity::Serious).text, "2 requests failed; the last: request 810, request 809");
    // The trace knows one of them too, and another one.
    s.went(808, 61 * SECOND, 63 * SECOND, "failed");
    s.went(809, 61 * SECOND, 64 * SECOND, "failed");
    s.went(807, 61 * SECOND, 65 * SECOND, "cancelled");
    s.went(806, 61 * SECOND, 66 * SECOND, "rejected");
    assert_eq!(s.finding("request_failed", Severity::Serious).text, "3 requests failed; the last: request 810, request 809, request 808");
    s.snapshot = None;
    assert_eq!(s.finding("request_failed", Severity::Serious).text, "2 requests failed; the last: request 809, request 808");

    s = healthy();
    // The trace has it as well, but once is enough.
    s.steps(1, 1500, |_| 24_000);
    let since = s.meta().created_unix_ms - 90_000;
    let open = json!({"kind": "step_slow", "severity": "warning", "since_unix_ms": since, "ended_unix_ms": null, "request": 812,
                      "value": 21.0, "limit": 20.9, "text": "Steps take 21 ms."});
    s.snapshot.as_mut().unwrap()["anomalies"].as_array_mut().unwrap().insert(0, open);
    assert_eq!(s.finding("step_slow", Severity::Warning).text, "Steps take 21 ms (open for 90.0 s, request 812)");
}

/// It is open, whether or not it says since when.
#[test]
fn an_open_anomaly_is_told_with_what_it_has() {
    let mut s = healthy();
    let now = s.meta().created_unix_ms;
    for (more, expected) in [
        (json!({}), "It is hot"),
        (json!({"request": 7}), "It is hot (request 7)"),
        (json!({"since_unix_ms": -5, "request": "7"}), "It is hot"),
        // The clock was set back since.
        (json!({"since_unix_ms": now + 60_000}), "It is hot (open for 0.0 ms)"),
        (
            json!({"since_unix_ms": 0, "request": u64::MAX}),
            &format!("It is hot (open for {} h {} min, request 18446744073709551615)", now / 3_600_000, now / 60_000 % 60),
        ),
    ] {
        let mut anomaly = json!({"kind": "gpu_throttled", "severity": "serious", "text": "It is hot."});
        anomaly.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.set("/anomalies/0", anomaly);
        assert_eq!(s.finding("gpu_throttled", Severity::Serious).text, expected);
    }
    for none in [json!(null), json!([]), json!("hot"), json!({"severity": "serious", "text": "It is hot."}), json!({"kind": 5})] {
        s.set("/anomalies/0", none);
        assert_eq!(s.findings(), []);
    }
    s.set("/anomalies/0", json!({"kind": "of_later", "severity": "awful"}));
    assert_eq!(s.finding("of_later", Severity::Warning).text, "the server gave no text");
}

#[test]
fn what_the_doctor_found() {
    let mut s = healthy();
    let check = |name: &str, status: &str| json!({"check": name, "status": status, "detail": format!("{name} is not well"), "advice": "mend it", "data": {}});
    s.doctor["checks"] = json!([check("driver", "fail"), check("memlock", "warn"), check("memory", "fail"), check("port", "fail"), check("artifact", "ok")]);
    let of = |s: &Server| s.findings().into_iter().map(|f| (f.kind, f.severity, f.advice.unwrap_or_default())).collect::<Vec<_>>();
    let driver = ("doctor_driver".to_string(), Severity::Serious, "mend it".to_string());
    let memlock = ("doctor_memlock".to_string(), Severity::Warning, "mend it".to_string());
    // The server runs: that there is no room for another one, and that its port is taken, is as it should be.
    assert_eq!(of(&s), [driver.clone(), memlock.clone()]);
    s.state("starting");
    let other = |name: &str| (name.to_string(), Severity::Serious, "mend it".to_string());
    assert_eq!(of(&s), [driver, other("doctor_memory"), other("doctor_port"), memlock]);
    // A check that says nothing more is still one that failed.
    s.doctor["checks"] = json!([{"check": "driver", "status": "fail"}, {"check": "x", "status": "of later"}, {"status": "fail"}, null]);
    assert_eq!(s.finding("doctor_driver", Severity::Serious).text, "the doctor gave no detail");
}

#[test]
fn the_worst_comes_first_and_files_that_cannot_be_read_last() {
    let mut s = healthy();
    s.reason = Reason::Fault { message: "it stopped".into() };
    s.set("/frame/spans_lost", json!(1));
    s.steps(1, 1500, |_| 24_000);
    s.doctor = json!([]);
    let kinds: Vec<String> = s.findings().into_iter().map(|f| f.kind).collect();
    assert_eq!(kinds, ["engine_failed", "step_slow", "spans_lost", "unreadable"]);
    // Nor is a page of metrics one that is no text.
    let mut parts = healthy().parts();
    parts.iter_mut().find(|p| p.path == part::METRICS).unwrap().bytes.push(0xff);
    let found = examine(&read(&common::packed(&parts)[..]).unwrap());
    assert_eq!(found.iter().map(|f| f.text.as_str()).collect::<Vec<_>>(), ["metrics.prom is not what this sparkplug can read"]);
}

/// Of a file that is empty, cut off, too deep or too long, the report says that. The others are looked at all the same.
#[test]
fn a_file_that_cannot_be_read_hides_no_other() {
    let deep = "[".repeat(100_000);
    let long = format!("{{\"x\": \"{}\"}}", "x".repeat(4 << 20));
    let texts = ["", "null", "5", "[{}]", "{\"checks\": [", "{\"error\": 1e999}", "\u{feff}{}", &deep, &long];
    for path in [part::SNAPSHOT, part::DOCTOR, part::FAULT] {
        for text in texts {
            let mut s = healthy();
            s.metrics += "sparkplug_device_errors_total 1\n";
            let mut parts = s.parts();
            parts.retain(|p| p.path != path);
            parts.push(Part { path, bytes: text.into() });
            let found = examine(&read(&common::packed(&parts)[..]).unwrap());
            let texts: Vec<&str> = found.iter().map(|f| f.text.as_str()).collect();
            assert_eq!(texts, ["1 request failed", &format!("{path} is not what this sparkplug can read")], "{path} {:.40}", text);
        }
    }
    // Nothing in them is nothing wrong.
    let empty = [part::METRICS, part::MEMINFO, part::TRACE, "host/pressure", "host/cgroup"].map(|path| Part { path, bytes: vec![] });
    assert_eq!(examine(&read(&common::packed(&empty)[..]).unwrap()), []);
}

#[test]
fn a_report_is_for_a_person_and_for_a_program() {
    let mut s = healthy();
    s.reason = Reason::Fault { message: "K05: the\u{61c}device\ndoes \u{1b}[31mnot\u{2029}answer".into() };
    s.state("failed");
    s.doctor["checks"][4] = json!({"check": "memlock", "status": "warn", "detail": "the limit is 8.0 MiB", "advice": "raise it", "data": {}});
    let report = Report::of(&s.bundle());
    let text = report.to_string();
    println!("{text}");
    let lines: Vec<&str> = text.lines().collect();
    let has = |line: &str| assert!(lines.contains(&line), "{line}\n\n{text}");
    has("version  sparkplug 0.1.0, commit 6d795e7");
    has("serves   nemochonk_nano on cuda");
    has("state    failed after 3 h 12 min; 2 requests active, 1 waiting");
    has("critical engine_failed      the engine failed: K05: the device does  [31mnot answer");
    has("warning  doctor_memlock     the limit is 8.0 MiB");
    has("                            → raise it");
    has("       2   2  mtp          600     25.68     26.42     26.50     2.00      50 %");
    assert!(lines[0].starts_with("bundle   of 20") && lines[0].ends_with("Z, because the engine failed"), "{}", lines[0]);

    // Every row is below the heads of its columns, whoever wrote the drafts.
    let mut of_all = healthy();
    for source in DraftSource::ALL {
        (0..12_000 / 8).for_each(|_| of_all.program(&[(source as u8 & 1, source); 2], 26_000));
    }
    let table = Report::of(&of_all.bundle()).to_string();
    let rows: Vec<&str> = table.lines().skip_while(|l| !l.starts_with(" streams")).collect();
    assert!(rows.len() > 5 && rows.iter().all(|r| r.chars().count() == rows[0].len()), "{}", rows.join("\n"));
    assert!(rows[0].len() < 80, "{}", rows[0].len());

    let v = report.to_json();
    assert_eq!((&v["state"], &v["bundle"]["version"], &v["findings"][0]["kind"]), (&json!("failed"), &json!("0.1.0"), &json!("engine_failed")));
    assert_eq!(v["findings"][1], json!({"kind": "doctor_memlock", "severity": "warning", "text": "the limit is 8.0 MiB", "advice": "raise it"}));
    let slowest = json!({"streams": 2, "k": 2, "source": "mtp", "steps": 600, "p50_us": 25678, "p95_us": 26418, "max_us": 26499, "tokens_per_step": 2.0, "acceptance": 0.5});
    assert_eq!((&v["steps"][0], v["steps"].as_array().unwrap().len()), (&slowest, 2));
    assert_eq!(v["bundle"]["files"].as_array().unwrap().len(), 5);

    let text = Report::of(&healthy().bundle()).to_string();
    assert!(text.contains("\nnothing here is wrong\n"), "{text}");
    // Of a server without the live page there is /metrics.
    let mut s = healthy();
    s.snapshot = None;
    s.metrics += "sparkplug_queue_depth 3\n\
                  sparkplug_build_info{version=\"0.1.0\",git_sha=\"6d795e7\",arch=\"nemochonk_nano\",recipe=\"w25-int4-mxfp8\",artifact_uuid=\"3f9a1c2e\"} 1\n";
    let text = Report::of(&s.bundle()).to_string();
    assert!(text.contains("\nserves   nemochonk_nano by the recipe w25-int4-mxfp8\nstate    busy; 2 requests active, 3 waiting\n"), "{text}");
    let empty = Report::of(&read(&common::packed(&[])[..]).unwrap());
    assert_eq!((empty.state, empty.steps.len(), empty.findings.len()), (None, 0, 0));
}

/// A bundle may come from anybody. What turns the text around or colours it is gone from both forms, and sums do not overflow.
#[test]
fn a_report_of_a_strange_bundle_can_be_printed() {
    let odd = "a\u{9b}31mb\u{202e}c\u{85}d\u{2028}e\u{7f}f\u{1b}]0;g\u{7}";
    let long = "words ".repeat(300);
    let mut s = healthy();
    s.set("/engine/arch", json!(odd));
    s.set("/engine/backend", json!(odd));
    s.set("/frame/gpu/throttle", Value::from(vec![odd; 5000]));
    let meta = Meta { reason: Reason::Fault { message: format!("{odd}{long}") }, version: odd.into(), git_sha: odd.into(), ..s.meta() };
    let mut out = vec![];
    write(&s.parts(), &meta, &Redactor::new(), &mut out).unwrap();
    let mut report = Report::of(&read(&out[..]).unwrap());
    let (text, json) = (report.to_string(), report.to_json());
    for text in [&text, &json.to_string()] {
        assert!(!text.chars().any(|c| c.is_control() && c != '\n' || matches!(c, '\u{2028}' | '\u{202e}')), "{text:?}");
        assert!(text.contains("a 31mb c d e f ]0;g"), "{text}");
    }
    // A program gets all of the message, and a person as much as is good to read.
    assert!(json["bundle"]["reason"]["fault"]["message"].as_str().unwrap().ends_with(&long));
    assert!(text.lines().all(|l| l.chars().count() < 700), "{text}");

    let file = sparkplug_diag::FileEntry { path: "a".into(), bytes: u64::MAX, crc32: 0 };
    report.manifest.files = vec![file.clone(), file];
    report.uptime_s = Some(f64::INFINITY);
    let text = report.to_string();
    assert!(text.contains("\nfiles    2 files with 18446744073709551615 bytes, as the manifest says\n"), "{text}");
}

/// Every shape of a trace is looked for in the snapshot, and what is known of a kind of anomaly belongs to each of that kind.
#[test]
fn many_shapes_and_anomalies_are_looked_at_in_a_moment() {
    let mut s = healthy();
    for i in 0..40_000u64 {
        let line = format!(
            "{{\"type\":\"span\",\"kind\":\"decode_step\",\"t_us\":{},\"dur_us\":9,\"batch\":{},\"rows\":{}}}\n",
            s.now_us + i,
            1 + i % 200,
            1 + i / 200
        );
        s.more += &line;
    }
    s.set("/frame/latency/steps", (0..40_000).map(|k| json!({"streams": 300, "k": k, "source": "mtp"})).collect());
    s.set("/anomalies", (0..20_000).map(|i| json!({"kind": if i % 2 == 0 { "memory_low" } else { "panic" }, "text": "It is so."})).collect());
    s.metrics += &"sparkplug_none_of_these{of=\"it\"} 5\n".repeat(100_000);
    s.metrics += "sparkplug_memory_refused_total 2\n";
    let bundle = s.bundle();
    let begin = computed_ms();
    let found = examine(&bundle);
    let took = computed_ms() - begin;
    let of = |text: &str| found.iter().filter(|f| f.text == text).count();
    assert_eq!((of("It is so"), of("It is so; 2 requests refused for want of memory"), found.len()), (10_000, 10_000, 20_000));
    assert!(took < 10_000, "{took} ms");
}

/// As many requests and silences as a file may have, made to keep the reader busy.
#[test]
fn a_long_trace_is_read_in_a_moment() {
    let mut text = String::new();
    for i in 0..60_000u64 {
        let line = |t, request| format!("{{\"type\":\"span\",\"kind\":\"first_token\",\"t_us\":{t},\"dur_us\":1,\"request\":{request}}}\n");
        text += &line(i * 2 * SECOND, i);
        text += &line(400_000 * SECOND - i, i);
    }
    let bundle = read(&common::packed(&[Part { path: part::TRACE, bytes: text.into() }])[..]).unwrap();
    let begin = computed_ms();
    assert_eq!(examine(&bundle).iter().map(|f| f.kind.as_str()).collect::<Vec<_>>(), ["engine_stuck"]);
    let took = computed_ms() - begin;
    assert!(took < 10_000, "{took} ms");
}

/// Files that say nonsense, but whose sums are right.
#[test]
fn nonsense_in_a_bundle_does_no_harm() {
    let mut s = healthy();
    s.fault = Some("it stopped".into());
    s.tel = Telemetry::default();
    s.steps(2, 40, |i| 18_000 + i);
    (0..9).for_each(|i| s.came(900 + i, s.now_us + i * SECOND));
    (0..5).for_each(|i| s.went(900 + i, s.now_us + i * SECOND, s.now_us + i * 2 * SECOND, "failed"));
    let parts = s.parts();
    let odd: [&[u8]; 11] = [b"18446744073709551615", b"-1", b"-0.0", b"1e308", b"null", b"\"\\u0000\"", b"[]", b"{}", b"0", b"", b"\xff"];
    let mut random = Random(3);
    for _ in 0..1500 {
        let mut parts = parts.clone();
        for p in &mut parts {
            for _ in 0..random.below(12) {
                let at = random.below(p.bytes.len());
                if random.below(3) == 0 {
                    p.bytes[at] = random.next() as u8;
                    continue;
                }
                // The next number becomes something else.
                let digit = |b: &u8| b.is_ascii_digit();
                let Some(from) = p.bytes[at..].iter().position(digit).map(|n| at + n) else { continue };
                let to = p.bytes[from..].iter().position(|b| !digit(b)).map_or(p.bytes.len(), |n| from + n);
                p.bytes.splice(from..to, odd[random.below(odd.len())].iter().copied());
            }
        }
        let mut out = vec![];
        let created_unix_ms = [0, u64::MAX, s.meta().created_unix_ms][random.below(3)];
        write(&parts, &Meta { created_unix_ms, ..s.meta() }, &Redactor::new(), &mut out).unwrap();
        let report = Report::of(&read(&out[..]).unwrap());
        let text = report.to_string() + &report.to_json().to_string();
        assert!(!text.chars().any(|c| c.is_control() && c != '\n'), "{text:?}");
        assert!(!["NaN", "inf ", "-0", "00000000000000000000000000"].iter().any(|odd| report.findings.iter().any(|f| f.text.contains(odd))), "{text}");
    }
    // Many steps, each as long as a number can say.
    s = healthy();
    for i in 0..30 {
        let line = json!({"type": "span", "kind": "decode_step", "t_us": s.now_us + i, "dur_us": u64::MAX, "request": 812, "batch": 1, "k": 2, "rows": 3});
        s.more += &format!("{line}\n");
    }
    let kinds: Vec<String> = s.findings().into_iter().map(|f| f.kind).collect();
    assert_eq!(kinds, ["engine_stuck", "step_slow", "step_stall"]);
}

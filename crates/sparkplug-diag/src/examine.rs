//! What is wrong, told from the files of a bundle.
//!
//! A server that watches itself has written its open anomalies into the snapshot, and they come first. The same
//! rules then go over the trace and the other files, as far as these say enough: a bundle may be from a
//! server without the live page, and one from a server that hangs has no anomaly for that.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::Value;
use sparkplug_core::telemetry::DraftSource;

use crate::{part, Bundle, Reason};

/// Larger documents are not looked at: read into values, they take many times their size.
const MAX_JSON: usize = 4 << 20;
const MAX_LINE: usize = 64 << 10;
/// The ring of a server has 16,384.
const MAX_SPANS: usize = 1 << 18;

const SECOND: u64 = 1_000_000;
/// So long without a sign of the engine while a request is there, and it is stuck. Its longest pass takes 2.3 s.
/// No client can make it wait: the server takes the tokens as they come, whether they are read or not.
const STUCK: u64 = 10 * SECOND;
/// Not stuck yet, but nothing that the engine does takes as long without leaving a span.
const SILENT: u64 = SECOND;
/// The steps are compared by medians of so much time, of so many steps at least.
const WINDOW: u64 = 10 * SECOND;
const FEW: usize = 20;

/// How bad it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    Serious,
    Critical,
}

impl Severity {
    pub fn name(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Serious => "serious",
            Severity::Critical => "critical",
        }
    }

    fn of(name: &str) -> Severity {
        let all = [Severity::Info, Severity::Serious, Severity::Critical];
        all.into_iter().find(|s| s.name() == name).unwrap_or(Severity::Warning)
    }
}

/// Something that is wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// The name of the rule: one of a running server's, such as `engine_failed` or `step_slow`; `request_failed`,
    /// `trace_gap` and `unreadable`; or `doctor_` and the name of a check.
    pub kind: String,
    pub severity: Severity,
    /// What was found, in a sentence.
    pub text: String,
    /// What to do about it, where that is known.
    pub advice: Option<String>,
}

/// What is wrong in a bundle, the worst first. Nothing, if it is of a healthy server.
pub fn examine(bundle: &Bundle) -> Vec<Finding> {
    Case::of(bundle).findings()
}

fn finding(kind: &str, severity: Severity, text: String) -> Option<Finding> {
    Some(Finding { kind: kind.into(), severity, text, advice: None })
}

/// Text from a file that somebody sent, fit for a terminal.
pub(crate) fn plain(text: &str) -> String {
    harmless(text, 600)
}

/// The same with another limit, in characters.
pub(crate) fn harmless(text: &str, most: usize) -> String {
    // What turns the direction of the text, and what begins a new line.
    let odd = |c: char| c.is_control() || matches!(c, '\u{61c}' | '\u{200e}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    text.chars().take(most).map(|c| if odd(c) { ' ' } else { c }).collect()
}

/// A number that these files can have. What they count and measure is not less than nothing, and a counter has 64 bits: anything
/// else is nonsense, and would be in a sentence as `-0`, `NaN` or 300 digits.
fn sane(n: f64) -> Option<f64> {
    (0.0..=u64::MAX as f64).contains(&n).then_some(n + 0.0)
}

/// `18.3 ms`, `2.4 s`, `3 h 12 min`.
pub(crate) fn time(us: u64) -> String {
    const TWO_MINUTES: u64 = 120 * SECOND;
    const TWO_HOURS: u64 = 7200 * SECOND;
    match us {
        0..SECOND => format!("{:.1} ms", us as f64 / 1e3),
        SECOND..TWO_MINUTES => format!("{:.1} s", us as f64 / 1e6),
        TWO_MINUTES..TWO_HOURS => format!("{} min", us / (60 * SECOND)),
        _ => format!("{} h {} min", us / (3600 * SECOND), us / (60 * SECOND) % 60),
    }
}

fn gib(bytes: f64) -> f64 {
    bytes / (1u64 << 30) as f64
}

/// `1 request`, `3 requests`.
pub(crate) fn count(n: u64, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// The files of a bundle, opened as far as they can be.
pub(crate) struct Case<'b> {
    pub bundle: &'b Bundle,
    pub snapshot: Value,
    doctor: Value,
    fault: Value,
    metrics: &'b str,
    pub trace: Trace,
    /// The files that are there and cannot be read.
    unreadable: Vec<&'static str>,
}

impl<'b> Case<'b> {
    pub fn of(bundle: &'b Bundle) -> Case<'b> {
        let mut unreadable = vec![];
        let mut json = |path: &'static str| {
            let Some(bytes) = bundle.part(path) else { return Value::Null };
            let value = Some(bytes).filter(|b| b.len() <= MAX_JSON).and_then(|b| serde_json::from_slice(b).ok());
            value.filter(Value::is_object).unwrap_or_else(|| {
                unreadable.push(path);
                Value::Null
            })
        };
        let (snapshot, doctor, fault) = (json(part::SNAPSHOT), json(part::DOCTOR), json(part::FAULT));
        let trace = Trace::of(bundle.part(part::TRACE).unwrap_or_default());
        if trace.damaged {
            unreadable.push(part::TRACE);
        }
        let metrics = bundle.part(part::METRICS).map_or(Ok(""), std::str::from_utf8).unwrap_or_else(|_| {
            unreadable.push(part::METRICS);
            ""
        });
        Case { bundle, snapshot, doctor, fault, metrics, trace, unreadable }
    }

    pub fn findings(&self) -> Vec<Finding> {
        let mut all: Vec<Finding> = self.engine_failed().into_iter().collect();
        let known: HashSet<String> = all.iter().map(|f| f.kind.clone()).collect();
        all.extend(self.anomalies().into_iter().filter(|a| !known.contains(&a.kind)));
        let rules = [
            self.engine_stuck(),
            self.trace_gap(),
            self.panics(),
            self.at_least_one("head_screen_wrong", Severity::Critical, "sparkplug_head_audit_disagreements_total", |n| {
                format!("the head screen chose another token than the full head in {}", count(n, "audit"))
            }),
            self.weights_damaged(),
            self.memory_low(),
            self.gpu_throttled(),
            self.request_failed(),
            self.step_slow(),
            self.drafts_wasted(),
            self.step_stall(),
            self.at_least_one("stream_stalled", Severity::Info, "sparkplug_streams_stalled_total", |n| {
                format!("{} broken off because the client did not read", count(n, "stream"))
            }),
            self.spans_lost(),
        ];
        for f in rules.into_iter().flatten() {
            match all.iter_mut().find(|a| a.kind == f.kind) {
                // The server has said it already, and it knew more, but not what to do about it.
                Some(said) => said.advice = said.advice.take().or(f.advice),
                None => all.push(f),
            }
        }
        all.extend(self.by_the_doctor());
        all.extend(self.unreadable.iter().filter_map(|path| finding("unreadable", Severity::Info, format!("{path} is not what this sparkplug can read"))));
        all.sort_by_key(|f| std::cmp::Reverse(f.severity));
        all
    }

    /// A number in the snapshot.
    pub fn number(&self, path: &str) -> Option<f64> {
        sane(self.snapshot.pointer(path)?.as_f64()?)
    }

    /// A list in the snapshot, empty without one.
    fn list(&self, path: &str) -> &[Value] {
        self.snapshot.pointer(path).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
    }

    /// A sample of `/metrics` by its name and labels. This text was made for the bundle. The snapshot is from up to
    /// some seconds before, and older if what makes it hangs as well.
    fn metric(&self, key: &str) -> Option<f64> {
        // The time of the sample may stand behind it.
        let line = |l: &str| sane(l.strip_prefix(key)?.strip_prefix([' ', '\t'])?.split_whitespace().next()?.parse().ok()?);
        self.metrics.lines().find_map(line)
    }

    /// The same, or else what the snapshot has of it.
    fn sample(&self, key: &str) -> Option<f64> {
        self.metric(key).or_else(|| sane(self.snapshot.get("series")?.get(key)?.as_f64()?))
    }

    /// The same of what is counted: 0 if nobody says it.
    fn counted(&self, key: &str) -> u64 {
        self.sample(key).unwrap_or(0.0) as u64
    }

    /// `ready`, `busy`, `failed` and so on, if the bundle says it.
    pub fn state(&self) -> Option<&str> {
        let states = ["starting", "ready", "busy", "draining", "stopped", "failed"];
        let of_metrics = states.into_iter().find(|s| self.metric(&format!("sparkplug_engine_state{{state=\"{s}\"}}")) == Some(1.0));
        of_metrics.or_else(|| self.snapshot.pointer("/frame/state")?.as_str())
    }

    /// Requests that the engine works on.
    pub fn active(&self) -> Option<u64> {
        self.metric("sparkplug_active_requests").or_else(|| self.number("/frame/load/active")).map(|n| n as u64)
    }

    /// Requests that wait for their turn.
    pub fn queued(&self) -> Option<u64> {
        self.metric("sparkplug_queue_depth").or_else(|| self.number("/frame/load/queued")).map(|n| n as u64)
    }

    /// A label of `sparkplug_build_info`, such as `arch`.
    pub fn build(&self, label: &str) -> Option<&str> {
        let mut labels = self.metrics.lines().find_map(|l| l.strip_prefix("sparkplug_build_info{"))?;
        loop {
            let (name, rest) = labels.split_once("=\"")?;
            // A quote that is part of the value has a backslash before it.
            let mut escaped = false;
            let end = rest.find(|c| {
                let ends = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                ends
            })?;
            if name.trim_start_matches([',', ' ']) == label {
                return Some(&rest[..end]);
            }
            labels = &rest[end + 1..];
        }
    }

    fn engine_failed(&self) -> Option<Finding> {
        let message = match &self.bundle.manifest.reason {
            Reason::Fault { message } => Some(message.as_str()),
            Reason::Asked => self.fault["error"].as_str(),
        };
        // It ends the server, whose error then says which prompt that was.
        let wrong = self.counted("sparkplug_self_checks_total{result=\"wrong\"}") > 0;
        if message.is_none() && self.state() != Some("failed") && !wrong {
            return None;
        }
        let text = match message.filter(|m| !m.is_empty()) {
            Some(m) => format!("the engine failed: {}", plain(m)),
            None if wrong => "the engine has failed: it gave a wrong answer to a self-check".into(),
            None => "the engine has failed and answers no request any more".into(),
        };
        let mut f = finding("engine_failed", Severity::Critical, text)?;
        f.advice = self.fault.is_object().then(|| format!("{} has the last spans before it", part::FAULT));
        Some(f)
    }

    fn anomalies(&self) -> Vec<Finding> {
        let open: Vec<&Value> = self.list("/anomalies").iter().filter(|a| a["ended_unix_ms"].is_null()).collect();
        if open.is_empty() {
            return vec![];
        }
        // What the server does not know, or only its log. It is looked for once: there may be many of a kind.
        let panic = self.last_panic();
        let memory: String = self.memory_before().into_iter().map(|(_, what)| format!("; {what}")).collect();
        let now = self.bundle.manifest.created_unix_ms;
        let found = open.into_iter().filter_map(|a| {
            let kind = plain(a["kind"].as_str()?);
            let text = plain(a["text"].as_str().unwrap_or("the server gave no text"));
            let since = a["since_unix_ms"].as_u64().map(|since| format!("open for {}", time(now.saturating_sub(since).saturating_mul(1000))));
            let more: Vec<String> = since.into_iter().chain(a["request"].as_u64().map(|id| format!("request {id}"))).collect();
            let more = if more.is_empty() { String::new() } else { format!(" ({})", more.join(", ")) };
            let known = match kind.as_str() {
                "panic" => &panic,
                "memory_low" => &memory,
                _ => "",
            };
            finding(&kind, Severity::of(a["severity"].as_str().unwrap_or_default()), format!("{}{more}{known}", text.trim_end_matches('.')))
        });
        found.collect()
    }

    fn at_least_one(&self, kind: &str, severity: Severity, sample: &str, text: impl Fn(u64) -> String) -> Option<Finding> {
        let n = self.sample(sample).filter(|n| *n >= 1.0)?;
        finding(kind, severity, text(n as u64))
    }

    fn engine_stuck(&self) -> Option<Finding> {
        let text = self.silent_at_the_end().or_else(|| {
            let gap = self.trace.silence.filter(|g| *g >= STUCK)?;
            Some(format!("no sign of the engine for {} while a request was open; then it went on", time(gap)))
        })?;
        finding("engine_stuck", Severity::Critical, text)
    }

    /// Whether the engine still gives no sign when the bundle is made, and somebody waits for it.
    fn silent_at_the_end(&self) -> Option<String> {
        let t = &self.trace;
        let (active, queued) = (self.active().unwrap_or(0), self.queued().unwrap_or(0));
        // The engine leaves a span when it takes a request. Of one that it has not taken, the trace says when it came.
        let (n, are, since) = match t.waiting {
            _ if active > 0 => (active, "active", t.last),
            (n, came) if n > 0 => (n, "waiting", t.last.max(came)),
            _ if queued > 0 && t.last == 0 => (queued, "waiting", 0),
            _ => return None,
        };
        // While an engine hangs its server refuses requests, and what is written of these takes the place of all that was
        // before it. Then the engine has given no sign since the first span that is left.
        let (since, at_least) = if since > 0 { (since, "") } else { (t.from?, "at least ") };
        // A trace that has lost its first line does not say when it was.
        let epoch = Some(t.epoch_unix_us).filter(|e| *e > 0)?;
        let now = self.bundle.manifest.created_unix_ms.saturating_mul(1000).saturating_sub(epoch);
        let silent = Some(now.saturating_sub(since)).filter(|s| *s >= STUCK && !matches!(self.state(), Some("failed" | "stopped")))?;
        let requests = if n == 1 { "a request is".into() } else { format!("{n} requests are") };
        Some(format!("no sign of the engine for {at_least}{}, and {requests} {are}", time(silent)))
    }

    fn trace_gap(&self) -> Option<Finding> {
        let gap = self.trace.silence.filter(|g| (SILENT..STUCK).contains(g))?;
        finding("trace_gap", Severity::Warning, format!("the trace has no span for {} while a request was open", time(gap)))
    }

    fn panics(&self) -> Option<Finding> {
        let of = |place: &str| {
            let in_metrics = self.sample(&format!("sparkplug_panics_total{{where=\"{place}\"}}")).map(|n| n as u64);
            self.fault["panics"][place].as_u64().max(in_metrics).unwrap_or(0)
        };
        let (engine, http, background) = (of("engine"), of("http"), of("background"));
        let n = engine.saturating_add(http).saturating_add(background);
        if n == 0 {
            return None;
        }
        let text = format!("{}: {engine} in the engine, {http} in handlers, {background} in the background", count(n, "panic"));
        finding("panic", Severity::Serious, text + &self.last_panic())
    }

    /// Where it was, for the end of a sentence. Only the file of a fault has that.
    fn last_panic(&self) -> String {
        let Some(last) = self.fault["panics"]["last"].as_array().and_then(|l| l.last()) else { return String::new() };
        let field = |name: &str| plain(last[name].as_str().unwrap_or("?"));
        format!("; the last one at {} in {}: {}", field("at"), field("thread"), field("message"))
    }

    fn weights_damaged(&self) -> Option<Finding> {
        let n = self.number("/weights/integrity/mismatches").filter(|n| *n >= 1.0)?;
        let mut f = finding("weights_damaged", Severity::Critical, format!("{} of weights in memory does not match its checksum", count(n as u64, "part")))?;
        f.advice = Some("restart the server; if it comes back, check the memory of the machine".into());
        Some(f)
    }

    fn memory_low(&self) -> Option<Finding> {
        let found: Vec<(Severity, String)> = self.memory_now().into_iter().chain(self.memory_before()).collect();
        let severity = found.iter().map(|f| f.0).max()?;
        let text: Vec<String> = found.into_iter().map(|f| f.1).collect();
        finding("memory_low", severity, text.join("; "))
    }

    /// The number behind `name` in a file of the kernel, such as `memory some avg10=`.
    fn of_the_host(&self, path: &str, name: &str) -> Option<f64> {
        let text = self.bundle.part(path).and_then(|b| std::str::from_utf8(b).ok())?;
        let number = |l: &str| sane(l.strip_prefix(name)?.split_whitespace().next()?.parse().ok()?);
        // A last line without its end is cut off, and so may its number be.
        text.split_inclusive('\n').filter(|l| l.ends_with('\n')).find_map(number)
    }

    fn memory_now(&self) -> Option<(Severity, String)> {
        let kib = |name: &str| sane(self.of_the_host(part::MEMINFO, name)? * 1024.0);
        // Total and available are from the same file, as each is of another moment. A server that knows neither writes zeros.
        let of_the_server = self.number("/frame/memory/total_bytes").zip(self.number("/frame/memory/available_bytes"));
        let of_the_machine = || kib("MemTotal:").zip(kib("MemAvailable:"));
        let known = |(total, _): &(f64, f64)| *total > 0.0;
        let memory = of_the_server.filter(known).or_else(|| of_the_machine().filter(known));
        let share = memory.map_or(1.0, |(total, available)| available / total);
        let waits = || self.of_the_host("host/pressure", "memory some avg10=");
        let pressure = self.number("/frame/memory/pressure_avg10").or_else(waits).unwrap_or(0.0).min(100.0);
        if share >= 0.05 && pressure <= 10.0 {
            return None;
        }
        let left = memory.map(|(total, available)| format!("{:.1} of {:.1} GiB of memory are available", gib(available), gib(total)));
        let waited = (pressure > 10.0).then(|| format!("something waited for memory {pressure:.0} % of the time"));
        let text: Vec<String> = left.into_iter().chain(waited).collect();
        Some((if share < 0.02 { Severity::Critical } else { Severity::Warning }, text.join(", and ")))
    }

    /// What came of it since the start, also if there is enough now. A unit or a container may allow less than the machine
    /// has. How much of that is in use says nothing: the pages of the weights are in it, and can go at any time.
    fn memory_before(&self) -> Vec<(Severity, String)> {
        let of = |name: &str| self.of_the_host("host/cgroup", name);
        let [out, killed] = ["memory.events oom ", "memory.events oom_kill "].map(|name| of(name).unwrap_or(0.0) as u64);
        let refused = self.counted("sparkplug_memory_refused_total");
        let limit = of("memory.max ").map(|most| format!(" (its limit is {:.1} GiB)", gib(most))).unwrap_or_default();
        let found = [
            (out, Severity::Warning, format!("the control group of the server ran out of memory {}{limit}", count(out, "time"))),
            (killed, Severity::Warning, format!("{} in the control group of the server killed for want of memory", count(killed, "program"))),
            (refused, Severity::Info, format!("{} refused for want of memory", count(refused, "request"))),
        ];
        found.into_iter().filter(|(n, ..)| *n > 0).map(|(_, severity, text)| (severity, text)).collect()
    }

    /// A bundle shows one moment, and a clock may be low while it rises. After some seconds the server says it itself. Its software
    /// power limit is no finding: many GPUs reach it under full load.
    fn gpu_throttled(&self) -> Option<Finding> {
        let why = self.snapshot.pointer("/frame/gpu/throttle")?.as_array()?;
        let why: Vec<&str> = why.iter().filter_map(Value::as_str).filter(|w| *w != "sw_power_cap").collect();
        (!why.is_empty()).then(|| finding("gpu_throttled", Severity::Info, format!("the GPU was slowed down at that moment: {}", plain(&why.join(", ")))))?
    }

    fn request_failed(&self) -> Option<Finding> {
        let failed = self.list("/recent").iter().chain(self.list("/frame/requests")).filter(|r| r["finish"] == "failed");
        let ids: BTreeSet<u64> = failed.filter_map(|r| r["id"].as_u64()).chain(self.trace.failed.iter().copied()).collect();
        // The engine counts them when it gives them up, and a handler when it hears of it.
        let counted = self.counted("sparkplug_requests_total{outcome=\"failed\"}").max(self.counted("sparkplug_device_errors_total"));
        let without_numbers = self.counted("sparkplug_numeric_faults_total");
        let n = counted.max(without_numbers).max(ids.len() as u64);
        let mut text = format!("{} failed", count(n, "request"));
        if without_numbers > 0 {
            let some = if without_numbers < n { format!(" {without_numbers} of them") } else { String::new() };
            text += &format!(",{some} because {} logits were not numbers", if without_numbers == 1 { "its" } else { "their" });
        }
        let last: Vec<String> = ids.iter().rev().take(5).map(|id| format!("request {id}")).collect();
        if !last.is_empty() {
            text += &format!("; the last: {}", last.join(", "));
        }
        let mut f = (n > 0).then(|| finding("request_failed", Severity::Serious, text))??;
        // Only known answers tell whether the engine is to blame or the request.
        f.advice =
            (without_numbers > 0).then(|| "if a self-check passes (`POST /selfcheck`), look for what the requests without numbers have in common".into());
        Some(f)
    }

    fn step_slow(&self) -> Option<Finding> {
        // Both files may have thousands of shapes. Of two with the same one the first counts.
        let mut best: HashMap<(u64, u64, &str), Option<u64>> = HashMap::new();
        for s in self.list("/frame/latency/steps") {
            if let (Some(streams), Some(k), Some(source)) = (s["streams"].as_u64(), s["k"].as_u64(), s["source"].as_str()) {
                best.entry((streams, k, source)).or_insert(s["best_p50_us"].as_u64());
            }
        }
        let slow = self.trace.slow(|shape| *best.get(&(shape.streams.into(), shape.k.into(), shape.source))?)?;
        let text = format!(
            "steps with {} were slow for {} of the last {}: a median of {}, against {} at their best",
            slow.shape,
            time(slow.lasted),
            time(self.trace.lasted()),
            time(slow.now),
            time(slow.best)
        );
        finding("step_slow", Severity::Warning, text)
    }

    fn step_stall(&self) -> Option<Finding> {
        let (n, shape, longest, usual) = self.trace.stalls()?;
        let longest = if n == 1 { time(longest) } else { format!("the longest {}", time(longest)) };
        let text = format!("{} took more than three times as long as usual: {longest} with {shape}, where {} is usual", count(n, "step"), time(usual));
        finding("step_stall", Severity::Info, text)
    }

    fn drafts_wasted(&self) -> Option<Finding> {
        let sources = self.snapshot.pointer("/frame/decode/by_source")?.as_object()?;
        // What a grammar was certain of is right every time, and says nothing about those who guess.
        let guessed = || sources.iter().filter(|(from, _)| *from != "forced").map(|(_, s)| s);
        let sum = |what: &str| sane(guessed().filter_map(|s| sane(s[what].as_f64()?)).sum());
        let (drafted, pays) = (sum("drafted")?, self.number("/frame/decode/pays_above")?);
        let acceptance = sum("accepted")? / drafted;
        if drafted < 500.0 || acceptance > pays - 0.03 {
            return None;
        }
        let text = format!("{:.0} % of {drafted:.0} drafts were accepted, and they pay above {:.0} %", 100.0 * acceptance, 100.0 * pays);
        finding("drafts_wasted", Severity::Warning, text)
    }

    /// That the ring of a bundle does not go back to the start is no loss. This is about what a reader missed.
    fn spans_lost(&self) -> Option<Finding> {
        let some = |n: u64, what: &str, missed: &str| (n > 0).then(|| format!("{} {missed}", count(n, what)));
        let of_the_page = self.number("/frame/spans_lost").unwrap_or(0.0) as u64;
        let of_the_file = self.counted("sparkplug_telemetry_records_dropped_total");
        let exported = |result: &str| self.counted(&format!("sparkplug_trace_export_spans_total{{result=\"{result}\"}}"));
        let text = [
            some(of_the_page, "span", "came too fast for the live page: its figures leave them out"),
            some(of_the_file, "finished request", "did not get into the trace file, or to a collector"),
            some(exported("dropped"), "span", "never reached the collector"),
            some(exported("rejected"), "span", "refused by the collector"),
        ];
        let text: Vec<String> = text.into_iter().flatten().collect();
        (!text.is_empty()).then(|| finding("spans_lost", Severity::Info, text.join("; ")))?
    }

    fn by_the_doctor(&self) -> Vec<Finding> {
        // Whether there is room for a server, and its port is free, was the question before this one started.
        let started = self.state().is_some_and(|s| s != "starting");
        let checks = self.doctor["checks"].as_array().map(Vec::as_slice).unwrap_or_default();
        let found = checks.iter().filter_map(|c| {
            let severity = match c["status"].as_str()? {
                "fail" => Severity::Serious,
                "warn" => Severity::Warning,
                _ => return None,
            };
            let name = c["check"].as_str()?;
            if started && matches!(name, "memory" | "port") {
                return None;
            }
            let detail = c["detail"].as_str().filter(|d| !d.is_empty()).unwrap_or("the doctor gave no detail");
            let mut f = finding(&format!("doctor_{}", plain(name)), severity, plain(detail))?;
            f.advice = c["advice"].as_str().map(plain);
            Some(f)
        });
        found.collect()
    }
}

/// Steps that can be compared with each other. `/metrics` and the live page tell them apart in the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Shape {
    pub streams: u32,
    /// The drafts that the windows of the program have rows for: the time goes by them. A stream may have fewer of its
    /// own, or none, and takes as long.
    pub k: u32,
    /// Where the drafts come from: `none`, `mtp`, `lookup`, `prediction` or `forced`.
    pub source: &'static str,
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}, K = {}", count(self.streams.into(), "stream"), self.k)?;
        if matches!(self.source, "none" | "mtp") {
            return Ok(());
        }
        write!(f, " and drafts by {}", self.source)
    }
}

/// One step of the engine, for all streams that were in it with drafts from the same source.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Step {
    start: u64,
    pub us: u64,
    pub shape: Shape,
    /// The streams and the rows for which the graph was built. The first step of one takes longer.
    graph: (u32, u32),
    /// Of how many streams there are spans, and what they add up to.
    pub seen: u32,
    pub tokens: u32,
    pub drafted: u32,
    pub accepted: u32,
}

/// `trace.jsonl`, as far as the rules need it. All times are µs since the start of the engine.
#[derive(Debug, Default)]
pub(crate) struct Trace {
    epoch_unix_us: u64,
    /// When the first span ended that is there, whoever has written it.
    from: Option<u64>,
    first: u64,
    last: u64,
    /// In the order of time.
    pub steps: Vec<Step>,
    /// The longest time without a sign of the engine while a request was there, from [`SILENT`] on.
    silence: Option<u64>,
    /// How many requests it has not taken yet, and when the first of them came.
    waiting: (u64, u64),
    /// The requests that failed.
    failed: BTreeSet<u64>,
    damaged: bool,
}

struct Slow {
    shape: Shape,
    now: u64,
    best: u64,
    lasted: u64,
}

impl Trace {
    fn of(text: &[u8]) -> Trace {
        let mut t = Trace::default();
        // What the engine did, from and to. And from when to when each request was there, and whether there is more
        // of it than that it came.
        let mut work: Vec<(u64, u64)> = vec![];
        let mut requests: HashMap<u64, (u64, u64, bool)> = HashMap::new();
        let mut spans = 0;
        for line in text.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            let v: Option<Value> = if line.len() <= MAX_LINE { serde_json::from_slice(line).ok() } else { None };
            let Some(v) = v else {
                t.damaged = true;
                continue;
            };
            if let Some(epoch) = v["epoch_unix_us"].as_u64() {
                t.epoch_unix_us = epoch;
            }
            if v["type"] != "span" || spans == MAX_SPANS {
                continue;
            }
            spans += 1;
            let (Some(start), Some(us)) = (v["t_us"].as_u64(), v["dur_us"].as_u64()) else {
                t.damaged = true;
                continue;
            };
            let end = start.saturating_add(us);
            t.from = Some(t.from.map_or(end, |from| from.min(end)));
            let kind = v["kind"].as_str().unwrap_or_default();
            // Whose trace a request belongs to is noted before the queue has taken it, or has not.
            if let Some(id) = v["request"].as_u64().filter(|_| !matches!(kind, "batch_step" | "trace_parent")) {
                let r = requests.entry(id).or_insert((start, end, false));
                *r = (start.min(r.0), end.max(r.1), r.2 || kind != "submitted");
                if kind == "finished" && v["finish"] == "failed" {
                    t.failed.insert(id);
                }
            }
            match kind {
                // A span is written when its pass ends. In one of such a length the engine hung, and gave no sign until then.
                "restore" | "prefill_chunk" | "first_token" | "decode_step" | "batch_step" => work.push((if us < STUCK { start } else { end }, end)),
                // The engine writes it when it takes the request.
                "queue_wait" => work.push((end, end)),
                // Other threads write `submitted` and some of `finished`, also while the engine hangs.
                _ => {}
            }
            if kind == "decode_step" {
                t.steps.push(step(&v, start, us));
            }
        }
        work.sort_unstable();
        t.first = work.first().map_or(0, |w| w.0);
        t.last = t.first;
        let mut requests: Vec<(u64, u64, bool)> = requests.into_values().collect();
        requests.sort_unstable();
        let waiting: Vec<u64> = requests.iter().filter(|r| !r.2).map(|r| r.0).collect();
        t.waiting = (waiting.len() as u64, waiting.first().copied().unwrap_or(0));
        // When some request was there, whichever.
        let mut there: Vec<(u64, u64)> = vec![];
        for (from, to, _) in requests {
            match there.last_mut() {
                Some(l) if from <= l.1 => l.1 = l.1.max(to),
                _ => there.push((from, to)),
            }
        }
        let mut there = there.into_iter().peekable();
        for (start, end) in work {
            if start > t.last.saturating_add(SILENT) {
                while let Some(&(from, to)) = there.peek().filter(|p| p.0 < start) {
                    let waited = to.min(start).saturating_sub(from.max(t.last));
                    t.silence = t.silence.max(Some(waited).filter(|w| *w >= SILENT));
                    if to > start {
                        break;
                    }
                    there.next();
                }
            }
            t.last = t.last.max(end);
        }
        // The streams of a step have a span each, with the same time.
        t.steps.sort_unstable();
        t.steps.dedup_by(|b, a| {
            let same = (a.start, a.us, a.shape) == (b.start, b.us, b.shape);
            if same {
                a.seen += b.seen;
                a.tokens = a.tokens.saturating_add(b.tokens);
                a.drafted = a.drafted.saturating_add(b.drafted);
                a.accepted = a.accepted.saturating_add(b.accepted);
            }
            same
        });
        t
    }

    /// From the first span to the last.
    pub fn lasted(&self) -> u64 {
        self.last - self.first
    }

    /// The steps of each shape, in the order of time.
    pub fn by_shape(&self) -> BTreeMap<Shape, Vec<&Step>> {
        let mut shapes: BTreeMap<Shape, Vec<&Step>> = BTreeMap::new();
        for s in &self.steps {
            shapes.entry(s.shape).or_default().push(s);
        }
        shapes
    }

    /// The shape that was slowest against its best median so far, where `best` may know an earlier one.
    fn slow(&self, best: impl Fn(&Shape) -> Option<u64>) -> Option<Slow> {
        let mut worst: Option<(f64, Slow)> = None;
        for (shape, steps) in self.by_shape() {
            // With several streams the mix of prompts alone gives 1.15.
            let limit = if shape.streams == 1 { 1.15 } else { 1.30 };
            let mut lowest = best(&shape).filter(|b| *b > 0);
            let (mut now, mut ratio, mut lasted) = (0, 0.0, 0);
            for window in steps.chunk_by(|a, b| a.start / WINDOW == b.start / WINDOW).filter(|w| w.len() >= FEW) {
                let median = quantile(window.iter().map(|s| s.us), 0.5);
                let r = median as f64 / lowest.unwrap_or(median).max(1) as f64;
                if r > limit {
                    lasted = window.iter().fold(lasted, |sum: u64, s| sum.saturating_add(s.us));
                    if r > ratio {
                        (now, ratio) = (median, r);
                    }
                }
                lowest = Some(lowest.map_or(median, |l| l.min(median)));
            }
            if ratio > worst.as_ref().map_or(0.0, |w| w.0) {
                worst = Some((ratio, Slow { shape, now, best: lowest.unwrap_or(0), lasted }));
            }
        }
        worst.map(|(_, slow)| slow)
    }

    /// How many single steps took three times the median of their shape, and of the longest one the shape,
    /// the time and the median.
    fn stalls(&self) -> Option<(u64, Shape, u64, u64)> {
        // The first step of a graph builds it.
        let mut graphs = HashSet::new();
        let first: HashSet<u64> = self.steps.iter().filter(|s| graphs.insert(s.graph)).map(|s| s.start).collect();
        // A program whose streams have drafts from several sources is a step of each of these shapes.
        let (mut stalled, mut worst) = (HashSet::new(), None);
        for (shape, steps) in self.by_shape().into_iter().filter(|(_, steps)| steps.len() >= FEW) {
            let usual = quantile(steps.iter().map(|s| s.us), 0.5);
            for s in steps.iter().filter(|s| s.us > usual.saturating_mul(3) && !first.contains(&s.start)) {
                stalled.insert(s.start);
                if worst.is_none_or(|(_, longest, _)| s.us > longest) {
                    worst = Some((shape, s.us, usual));
                }
            }
        }
        worst.map(|(shape, longest, usual)| (stalled.len() as u64, shape, longest, usual))
    }
}

/// The span of one stream in a step.
fn step(v: &Value, start: u64, us: u64) -> Step {
    let field = |name: &str| v[name].as_u64().unwrap_or(0).min(u16::MAX.into()) as u32;
    // `k` counts the drafts of this stream, and the window may have rows for more of them.
    let (k, rows) = (field("k"), field("rows"));
    let window = rows.saturating_sub(1);
    // An older trace does not name the source. Without a drafter, further rows are drafts of the host.
    let (source, drafted) = match DraftSource::ALL.map(DraftSource::name).into_iter().find(|name| v["source"] == *name) {
        Some(name) => (name, k),
        None if k > 0 => ("mtp", k),
        None if window > 0 => ("lookup", window),
        None => ("none", 0),
    };
    Step {
        start,
        us,
        shape: Shape { streams: field("batch"), k: window, source },
        graph: (field("graph_batch"), rows),
        seen: 1,
        tokens: field("n_emit").max(1),
        drafted,
        accepted: field("n_acc").min(drafted),
    }
}

/// The value below which the share `q` of them is; 0 without any.
pub(crate) fn quantile(values: impl Iterator<Item = u64>, q: f64) -> u64 {
    let mut v: Vec<u64> = values.collect();
    let i = (q * v.len().saturating_sub(1) as f64).round() as usize;
    if v.is_empty() {
        return 0;
    }
    *v.select_nth_unstable(i).1
}

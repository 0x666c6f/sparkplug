//! `GET /metrics` (API_AND_CLI.md §6.8): Prometheus text format 0.0.4, every series prefixed
//! `sparkplug_`. Three sources: what only the HTTP layer knows (how a response ended, tool-call
//! JSON, connection counters), the engine's counters, and the engine's telemetry (ADR-007).
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use sparkplug_core::telemetry::{us_to_secs, HistSnapshot, Histogram, LATENCY_BUCKETS_US};
use sparkplug_core::Health;

use crate::{guard, AppState};

/// How a request to generate ended, as the client saw it (`requests_total{outcome}`): one of `/v1/chat/completions`,
/// `/v1/completions` or `/v1/responses`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// EOS or a stop string.
    Stop,
    /// `max_tokens` or the context.
    Length,
    ToolCalls,
    /// The client went away, or the server cancelled the request while shutting down.
    Cancelled,
    /// Refused: the queue was full, the wait in it too long, the machine's memory was full, or the engine was not
    /// accepting. Also one that had begun, for which there was no memory or no token that it may go on with.
    Rejected,
    /// The engine failed after admission.
    Failed,
}

impl Outcome {
    pub const ALL: [Outcome; 6] = [Outcome::Stop, Outcome::Length, Outcome::ToolCalls, Outcome::Cancelled, Outcome::Rejected, Outcome::Failed];

    pub fn name(self) -> &'static str {
        match self {
            Outcome::Stop => "stop",
            Outcome::Length => "length",
            Outcome::ToolCalls => "tool_calls",
            Outcome::Cancelled => "cancelled",
            Outcome::Rejected => "rejected",
            Outcome::Failed => "failed",
        }
    }
}

/// What the server measured about a request that ran to an answer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Rates {
    /// Admission to finish.
    pub request: Duration,
    /// Prompt rows computed (prompt − cached) and the time from admission to the first token.
    pub prefill: Option<(u32, Duration)>,
    /// Tokens after the first and the time they took.
    pub decode: Option<(u32, Duration)>,
}

/// Counters of the HTTP layer.
#[derive(Debug)]
pub struct ServerMetrics {
    outcomes: [AtomicU64; 6],
    streams_stalled: AtomicU64,
    tool_call_invalid_json: AtomicU64,
    request_seconds: Histogram,
    /// `f64` bits; 0 until a request finished.
    decode_tps: AtomicU64,
    prefill_tps: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        ServerMetrics {
            outcomes: Default::default(),
            streams_stalled: AtomicU64::new(0),
            tool_call_invalid_json: AtomicU64::new(0),
            request_seconds: Histogram::new(LATENCY_BUCKETS_US),
            decode_tps: AtomicU64::new(0),
            prefill_tps: AtomicU64::new(0),
        }
    }
}

impl ServerMetrics {
    pub fn count(&self, o: Outcome) {
        self.outcomes[o as usize].fetch_add(1, Relaxed);
    }

    pub fn outcome(&self, o: Outcome) -> u64 {
        self.outcomes[o as usize].load(Relaxed)
    }

    /// A stream was broken off because its client did not read it.
    pub fn stream_stalled(&self) {
        self.streams_stalled.fetch_add(1, Relaxed);
    }

    pub fn streams_stalled(&self) -> u64 {
        self.streams_stalled.load(Relaxed)
    }

    pub fn invalid_tool_call_json(&self, n: u64) {
        self.tool_call_invalid_json.fetch_add(n, Relaxed);
    }

    pub fn tool_call_invalid_json(&self) -> u64 {
        self.tool_call_invalid_json.load(Relaxed)
    }

    /// Folds the timings of a finished request into the histogram and the two "last request" gauges.
    pub fn observe(&self, r: &Rates) {
        self.request_seconds.observe(r.request.as_micros() as u64);
        let rate = |(n, d): (u32, Duration)| (d > Duration::ZERO && n > 0).then(|| n as f64 / d.as_secs_f64());
        if let Some(tps) = r.decode.and_then(rate) {
            self.decode_tps.store(tps.to_bits(), Relaxed);
        }
        if let Some(tps) = r.prefill.and_then(rate) {
            self.prefill_tps.store(tps.to_bits(), Relaxed);
        }
    }

    pub fn request_seconds(&self) -> HistSnapshot {
        self.request_seconds.snapshot()
    }

    pub fn decode_tokens_per_second(&self) -> f64 {
        f64::from_bits(self.decode_tps.load(Relaxed))
    }

    pub fn prefill_tokens_per_second(&self) -> f64 {
        f64::from_bits(self.prefill_tps.load(Relaxed))
    }
}

struct Page(String);

impl Page {
    fn series(&mut self, name: &str, kind: &str, help: &str, lines: &[(String, String)]) {
        let _ = writeln!(self.0, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} {kind}");
        for (labels, v) in lines {
            let _ = writeln!(self.0, "sparkplug_{name}{labels} {v}");
        }
    }
    fn counter(&mut self, name: &str, help: &str, v: u64) {
        self.series(name, "counter", help, &[(String::new(), v.to_string())]);
    }
    fn gauge(&mut self, name: &str, help: &str, v: impl std::fmt::Display) {
        self.series(name, "gauge", help, &[(String::new(), v.to_string())]);
    }
    /// A histogram of µs observations, rendered in seconds.
    fn histogram(&mut self, name: &str, help: &str, s: &HistSnapshot) {
        let _ = writeln!(self.0, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} histogram");
        let mut cum = 0;
        for (i, b) in s.bounds.iter().enumerate() {
            cum += s.counts[i];
            let _ = writeln!(self.0, "sparkplug_{name}_bucket{{le=\"{}\"}} {cum}", us_to_secs(*b));
        }
        cum += s.counts[s.bounds.len()];
        let _ = writeln!(self.0, "sparkplug_{name}_bucket{{le=\"+Inf\"}} {cum}");
        let _ = writeln!(self.0, "sparkplug_{name}_sum {}", us_to_secs(s.sum));
        let _ = writeln!(self.0, "sparkplug_{name}_count {}", s.count);
    }
}

/// A label value: `\`, `"` and newlines escaped.
fn label(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// The whole exposition: the text that `/metrics` answers with.
pub fn render(s: &AppState) -> String {
    let (e, cfg, m) = (s.engine(), s.config(), s.metrics());
    // Before the engine's own series: a page without active requests has in those what each of them left.
    let st = e.stats();
    let info = e.info();
    let mut p = Page(String::with_capacity(16 << 10));
    p.series(
        "build_info",
        "gauge",
        "The build and the artifact it serves.",
        &[(
            format!(
                "{{version=\"{}\",git_sha=\"{}\",arch=\"{}\",recipe=\"{}\",artifact_uuid=\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                label(&cfg.git_sha),
                info.arch.name(),
                info.recipe.name(),
                label(&cfg.artifact_uuid)
            ),
            "1".into(),
        )],
    );
    let h = s.guard().health();
    let states = [
        ("starting", Health::Starting),
        ("ready", Health::Ready),
        ("busy", Health::Busy),
        ("draining", Health::Draining),
        ("stopped", Health::Stopped),
        ("failed", Health::Failed),
    ];
    p.series("engine_state", "gauge", "1 for the engine's state.", &states.map(|(n, x)| (format!("{{state=\"{n}\"}}"), ((h == x) as u8).to_string())));
    p.series(
        "requests_total",
        "counter",
        "Requests to generate (chat completions, completions, responses) by how they ended.",
        &Outcome::ALL.map(|o| (format!("{{outcome=\"{}\"}}", o.name()), m.outcome(o).to_string())),
    );
    p.counter("streams_stalled_total", "Streams broken off because the client did not read them.", m.streams_stalled());
    p.gauge("queue_depth", "Requests waiting for admission.", st.queued);
    p.gauge("active_requests", "Requests between admission and finish.", st.active);
    p.gauge("max_concurrency", "Configured --max-concurrency.", cfg.max_concurrency);
    p.counter("prompt_tokens_total", "Prompt tokens of admitted requests.", st.prompt_tokens);
    p.counter("prompt_tokens_cached_total", "Prompt tokens restored from the prefix cache.", st.cached_tokens);
    p.counter("generation_tokens_total", "Emitted tokens.", st.generated_tokens);
    p.counter("prefix_cache_restored_tokens_total", "Prompt tokens whose state came from a checkpoint.", st.cached_tokens);
    p.counter(
        "prefix_cache_recomputed_tokens_total",
        "Prompt tokens prefilled again: the tail after the restore point.",
        st.prompt_tokens.saturating_sub(st.cached_tokens),
    );
    // `sampler_steps_total{site}` is the engine's own series (`Telemetry::render`).
    p.histogram("request_seconds", "Admission to finish.", &m.request_seconds());
    p.gauge("decode_tokens_per_second", "Decode rate of the last finished request.", m.decode_tokens_per_second());
    p.gauge("prefill_tokens_per_second", "Prefill rate of the last finished request.", m.prefill_tokens_per_second());
    p.counter("tool_call_invalid_json_total", "Tool calls returned with arguments that are not valid JSON.", m.tool_call_invalid_json());
    p.counter("device_errors_total", "Requests ended by a device or numeric fault.", st.failed - st.refused);
    p.counter("numeric_faults_total", "Of these, the ones whose own logits were not numbers. The engine goes on.", st.numeric_faults);
    p.counter(
        "kv_out_of_memory_total",
        "Requests ended because the device had no memory for their KV rows (--on-demand-kv). The engine goes on.",
        st.out_of_memory,
    );
    p.gauge(
        "kv_on_demand_reserved_bytes",
        "Virtual address space reserved for on-demand KV and indexer arenas (--on-demand-kv).",
        st.kv_on_demand_reserved_bytes,
    );
    p.gauge(
        "kv_on_demand_mapped_bytes",
        "Physical device memory currently mapped for on-demand KV and indexer arenas (--on-demand-kv).",
        st.kv_on_demand_mapped_bytes,
    );
    p.gauge("step_graphs", "Step programs captured as CUDA graphs: at most one for each shape of a step that ran. All are kept until the end.", st.step_graphs);
    p.gauge(
        "step_graph_host_bytes",
        "Host memory of the captured step graphs. An estimate: what the process grew by while each was captured. 0 on the reference backend.",
        st.step_graph_host_bytes,
    );
    // A server that takes no pictures does not speak of them.
    if s.engine().info().pictures.is_some() {
        p.counter(
            "pictures_encoded_total",
            "Pictures that the image encoder has read (--vision). One in the prefix cache or the picture cache is not read again.",
            st.pictures_encoded,
        );
        p.counter("picture_turns_total", "Turns of the engine in which the image encoder ran.", st.picture_turns);
        let hits = "Pictures that a prompt needed and whose rows were kept from an earlier one (--vision-cache-budget).";
        p.counter("picture_cache_hits_total", hits, st.picture_cache_hits);
        p.counter("picture_cache_misses_total", "Pictures that a prompt needed and whose rows were not kept.", st.picture_cache_misses);
        p.gauge("picture_cache_bytes", "Rows of pictures that are kept now, in host memory.", st.picture_cache_bytes);
        p.gauge("picture_cache_budget_bytes", "The most that these rows may take (--vision-cache-budget).", s.engine().config().picture_cache);
        let spec = s.engine().info().pictures;
        let pixels = spec.map_or(0, |p| p.max_tokens as u64 * (p.stride as u64).pow(2));
        p.gauge("picture_max_pixels", "Pixels of a picture that the image encoder reads; a larger one is scaled down (--vision-max-pixels).", pixels);
        let most = s.engine().config().max_new_pictures as u64;
        p.gauge("picture_max_new", "Pictures that the image encoder reads for one request at most (--vision-max-new-pictures).", most);
        let (held, most) = s.picture_bytes().unwrap_or_default();
        p.gauge("picture_request_bytes", "What requests that wait or are being read hold for their pictures now, in host memory.", held);
        p.gauge("picture_request_budget_bytes", "The most that this may be (--vision-request-budget).", most);
    }
    let kv = &st.kv_pages;
    p.gauge("kv_pool_pages", "Pages of 256 tokens in the KV pool that the slots share (--kv-pool); 0 where each slot has memory of its own.", kv.total);
    p.gauge("kv_pool_pages_free", "Of these, the ones that hold nothing.", kv.free);
    p.gauge("kv_pool_pages_used", "Of these, the ones that hold rows of a conversation, or of several.", kv.total - kv.free);
    p.gauge("kv_pool_pages_used_peak", "The most pages that were in use at a time.", kv.peak);
    p.gauge("kv_pool_pages_reserved", "Free pages promised to running requests.", kv.reserved);
    p.gauge("kv_pool_pages_shared", "Pages in use that several conversations have in common.", kv.shared);
    p.gauge("kv_pool_pages_idle", "Pages in use that no running request has: they are given up when one needs them.", kv.idle);
    p.gauge("kv_pool_published", "Conversations that are kept without a slot.", kv.published);
    p.counter("kv_pool_evictions_total", "Conversations given up for the pages they held.", kv.evicted);
    p.counter("kv_pool_page_copies_total", "Pages copied because a request went on in the middle of one that is shared.", kv.copies);
    p.counter("kv_pool_waits_total", "Requests that waited because the pool had no room for their prompt.", st.waited_for_pages);
    p.counter("kv_pool_ended_total", "Answers that ended with `length` because the pool was full.", st.ended_for_pages);
    let memory = |of: fn(&guard::Memory) -> u64| s.guard().memory().map_or(0, of);
    p.counter("memory_refused_total", "Requests refused because the machine had no memory for their state.", memory(guard::Memory::refused));
    p.gauge("memory_promised_bytes", "What the running requests may still take of the machine's memory.", memory(guard::Memory::promised));
    p.gauge("memory_reserve_bytes", "What a request has to leave of the machine's memory; 0 where none asks for any.", memory(guard::Memory::reserve));
    let checks = s.guard().check().tally();
    let results = [("passed", checks.passed), ("wrong", checks.wrong)];
    let results = results.map(|(name, n)| (format!("{{result=\"{name}\"}}"), n.to_string()));
    p.series("self_checks_total", "counter", "Self-checks that came to a result; a wrong one ends the server.", &results);
    p.gauge("self_check_prompts", "Prompts with known answers that a self-check asks; 0 if the server has none.", checks.prompts);
    p.gauge("self_check_last_pass_timestamp_seconds", "When a self-check last passed, in seconds since 1970; 0 if none has.", checks.last_pass);
    p.gauge("self_check_seconds", "What the last self-check that passed took.", checks.took.as_secs_f64());
    let c = s.connections();
    p.counter("http_connections_total", "Accepted sockets.", c.accepted.load(Relaxed));
    p.counter("http_connections_nodelay_total", "Accepted sockets with TCP_NODELAY.", c.nodelay.load(Relaxed));
    e.telemetry().render_prometheus(&mut p.0);
    p.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outcomes_are_counted_by_name() {
        let m = ServerMetrics::default();
        m.count(Outcome::Stop);
        m.count(Outcome::ToolCalls);
        m.count(Outcome::ToolCalls);
        assert_eq!(
            Outcome::ALL.map(|o| (o.name(), m.outcome(o))),
            [("stop", 1), ("length", 0), ("tool_calls", 2), ("cancelled", 0), ("rejected", 0), ("failed", 0)]
        );
        m.invalid_tool_call_json(2);
        assert_eq!(m.tool_call_invalid_json(), 2);
    }

    #[test]
    fn rates_are_those_of_the_last_request_that_had_them() {
        let m = ServerMetrics::default();
        assert_eq!((m.decode_tokens_per_second(), m.prefill_tokens_per_second()), (0.0, 0.0));
        let ms = Duration::from_millis;
        m.observe(&Rates { request: ms(1_500), prefill: Some((1_000, ms(500))), decode: Some((99, ms(990))) });
        assert_eq!((m.decode_tokens_per_second(), m.prefill_tokens_per_second()), (100.0, 2_000.0));
        // One token: no decode rate, the gauge keeps its value.
        m.observe(&Rates { request: ms(20), prefill: Some((64, ms(16))), decode: None });
        assert_eq!((m.decode_tokens_per_second(), m.prefill_tokens_per_second()), (100.0, 4_000.0));
        m.observe(&Rates { request: ms(20), prefill: Some((64, Duration::ZERO)), decode: Some((0, ms(5))) });
        assert_eq!((m.decode_tokens_per_second(), m.prefill_tokens_per_second()), (100.0, 4_000.0));
        let h = m.request_seconds();
        assert_eq!((h.count, h.sum), (3, 1_540_000));
    }

    #[test]
    fn histograms_and_labels_follow_the_text_format() {
        let m = ServerMetrics::default();
        m.observe(&Rates { request: Duration::from_millis(240), ..Default::default() });
        let mut p = Page(String::new());
        p.histogram("request_seconds", "Admission to finish.", &m.request_seconds());
        assert!(p.0.starts_with("# HELP sparkplug_request_seconds Admission to finish.\n# TYPE sparkplug_request_seconds histogram\n"), "{}", p.0);
        assert!(p.0.contains("sparkplug_request_seconds_bucket{le=\"0.234\"} 0\nsparkplug_request_seconds_bucket{le=\"0.25\"} 1\n"), "{}", p.0);
        assert!(
            p.0.ends_with("sparkplug_request_seconds_bucket{le=\"+Inf\"} 1\nsparkplug_request_seconds_sum 0.24\nsparkplug_request_seconds_count 1\n"),
            "{}",
            p.0
        );
        assert_eq!(label("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}

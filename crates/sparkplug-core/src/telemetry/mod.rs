//! Default-on, high-precision telemetry (ADR-007).
//!
//! The engine thread is the producer: per-step and per-phase spans go into a lock-free ring
//! ([`SpanRing`]), histograms and counters are atomics, and one [`RequestRecord`] per request is
//! handed to the flight recorder over a channel. Nothing here takes a lock, allocates per step or
//! blocks the engine; formatting (Prometheus text, JSONL) happens on the reader's thread.
//! Clocks are `u64` microseconds since the telemetry epoch (engine start).
mod gaps;
mod hist;
mod jsonl;
mod live;
mod loss;
mod meminfo;
mod pauses;
mod ring;
mod shape;
mod smooth;
mod trace;

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, SyncSender};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub use gaps::GapTracker;
pub use hist::{us_to_secs, HistSnapshot, Histogram, Quantiles, BATCH_BUCKETS, LATENCY_BUCKETS_US, STEP_BUCKETS_US};
pub use jsonl::FlightRecorder;
pub use live::LiveCounters;
pub use loss::{CacheLoss, LossReason};
pub use meminfo::{MemInfo, ProcessMemory};
pub use pauses::{Pause, PauseCause, PauseTotals, Pauses, LONG_PAUSE_US};
pub use ring::{
    LossNote, RestoreNote, RestoreSource, Span, SpanKind, SpanRing, StepNote, StepShapeWord, SUBMITTED_CONSTRAINED, SUBMITTED_IGNORE_EOS, SUBMITTED_LOGPROBS,
    SUBMITTED_STREAM,
};
use shape::ShapeTable;
pub use shape::{DraftSource, ShapeSteps};
pub use smooth::{Fairness, Shares, FAIR_WINDOW_US};
pub use trace::{Field, TraceContext, TraceExport};

use crate::profile::{ProfileResolution, ResolvedProfile};

/// Draft positions counted: a window holds the request's last token and up to seven drafts.
pub const MTP_POSITIONS: usize = 7;

/// What a number was measured under. K = 0 lossless numbers are never mixed with the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum Mode {
    /// K = 0 with the recipe's reference numerics: the parity configuration.
    #[default]
    LosslessK0 = 0,
    /// At least one step ran with K > 0 (exact verification: distribution unchanged, speed changed).
    Speculative = 1,
    /// An approximation beyond the recipe was enabled (more aggressive router pruning or head
    /// screening than the recipe's reference); outputs may differ from the parity reference.
    Lossy = 2,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::LosslessK0, Mode::Speculative, Mode::Lossy];

    /// Lossy dominates: a lossy speculative run is lossy.
    pub fn of(k_max: u8, lossy: bool) -> Mode {
        if lossy {
            Mode::Lossy
        } else if k_max > 0 {
            Mode::Speculative
        } else {
            Mode::LosslessK0
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::LosslessK0 => "lossless_k0",
            Mode::Speculative => "speculative",
            Mode::Lossy => "lossy",
        }
    }

    pub fn from_code(c: u8) -> Mode {
        Mode::ALL.get(c as usize).copied().unwrap_or(Mode::Lossy)
    }
}

/// How a request used the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum CacheOutcome {
    /// Nothing restored.
    #[default]
    Miss = 0,
    /// The whole prompt was already in a slot's history (the same prompt again).
    Repeat = 1,
    /// A cached prefix was restored and the prompt continues past the slot's history (next turn).
    Continuation = 2,
}

impl CacheOutcome {
    pub const ALL: [CacheOutcome; 3] = [CacheOutcome::Miss, CacheOutcome::Repeat, CacheOutcome::Continuation];

    /// From the restore point, the shared prefix with the matched slot and the prompt length.
    pub fn classify(cached: u64, shared_prefix: u64, prompt_len: u64) -> CacheOutcome {
        if cached == 0 {
            CacheOutcome::Miss
        } else if shared_prefix >= prompt_len {
            CacheOutcome::Repeat
        } else {
            CacheOutcome::Continuation
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CacheOutcome::Miss => "miss",
            CacheOutcome::Repeat => "repeat",
            CacheOutcome::Continuation => "continuation",
        }
    }

    fn from_code(c: u64) -> CacheOutcome {
        CacheOutcome::ALL.get(c as usize).copied().unwrap_or_default()
    }
}

/// How a request ended, one that never ran included ([`SpanKind::Finished`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum Ending {
    /// A stop token.
    Stop = 0,
    /// `max_new_tokens`, or the end of the context.
    Length = 1,
    /// Its client left, or the engine stopped.
    Cancelled = 2,
    #[default]
    Failed = 3,
    /// Not taken: the queue was full, or the engine had begun to stop. Or given up without a fault: there was no
    /// memory left for it, or its constraint allowed no token.
    Rejected = 4,
}

impl Ending {
    pub const ALL: [Ending; 5] = [Ending::Stop, Ending::Length, Ending::Cancelled, Ending::Failed, Ending::Rejected];

    pub fn name(self) -> &'static str {
        match self {
            Ending::Stop => "stop",
            Ending::Length => "length",
            Ending::Cancelled => "cancelled",
            Ending::Failed => "failed",
            Ending::Rejected => "rejected",
        }
    }

    pub fn from_code(c: u64) -> Ending {
        Ending::ALL.get(c as usize).copied().unwrap_or_default()
    }
}

/// Where a thread was that panicked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PanicSite {
    /// The engine's thread. The engine counts these itself.
    Engine = 0,
    /// A handler of the HTTP server.
    Http = 1,
    /// Any other thread.
    Background = 2,
}

impl PanicSite {
    pub const ALL: [PanicSite; 3] = [PanicSite::Engine, PanicSite::Http, PanicSite::Background];

    pub fn name(self) -> &'static str {
        match self {
            PanicSite::Engine => "engine",
            PanicSite::Http => "http",
            PanicSite::Background => "background",
        }
    }
}

/// Why the tokens of a step K14 sampled were sampled again on the host from the full head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HeadFallback {
    /// The screen kept more candidates than its cap, or K14's draw kept more tokens than its
    /// working set holds (`SPK_SV_KEEP_MAX`).
    Overflow = 0,
    /// The audit found a token the full head does not sample.
    Audit = 1,
}

impl HeadFallback {
    pub const ALL: [HeadFallback; 2] = [HeadFallback::Overflow, HeadFallback::Audit];

    pub fn name(self) -> &'static str {
        match self {
            HeadFallback::Overflow => "overflow",
            HeadFallback::Audit => "audit",
        }
    }
}

/// Drafted and accepted counts by draft position for one step of `k` drafts with `n_acc` accepted.
pub fn mtp_observe(k: u8, n_acc: u8) -> ([u32; MTP_POSITIONS], [u32; MTP_POSITIONS]) {
    let (mut d, mut a) = ([0; MTP_POSITIONS], [0; MTP_POSITIONS]);
    for pos in 0..(k as usize).min(MTP_POSITIONS) {
        d[pos] = 1;
        a[pos] = (n_acc as usize > pos) as u32;
    }
    (d, a)
}

/// One eager prefill pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkRecord {
    pub start: u64,
    pub rows: u32,
    pub dur_us: u64,
}

/// Everything measured about one request, exact (not bucketed).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestRecord {
    pub request: u64,
    pub slot: u32,
    pub mode: Mode,
    /// The runtime profile of the engine that served it (ADR-011).
    pub runtime_profile: ResolvedProfile,
    pub k_requested: u8,
    /// The largest K any of its steps ran with (fewer than asked for where that pays, or where the program has no more rows).
    pub k_effective_max: u8,
    /// The largest batch any of its decode steps ran in.
    pub max_batch: u32,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub shared_prefix: u64,
    pub cache: CacheOutcome,
    /// Why the rest of the prompt was read; `None` if the prefix cache was not asked, or if there was no rest.
    pub loss: Option<CacheLoss>,
    pub queue_wait_us: u64,
    /// Prefix-cache lookup and restore (`StatePool::acquire` and the slot record write).
    pub restore_us: u64,
    pub prefill_us: u64,
    pub prefill_chunks: Vec<ChunkRecord>,
    /// Submit → first token sent (includes the queue wait).
    pub ttft_us: u64,
    pub completion_tokens: u32,
    pub decode_steps: u32,
    pub step_us: Quantiles,
    pub itl_us: Quantiles,
    /// Mean time per output token after the first.
    pub tpot_us: u64,
    pub mtp_drafted: [u32; MTP_POSITIONS],
    pub mtp_accepted: [u32; MTP_POSITIONS],
    /// Mean tokens committed per decode step, `1 + mean accepted drafts` (1.0 at K = 0; 0 without steps).
    pub mean_a: f64,
    pub head_candidates: u64,
    pub finish: &'static str,
    /// KV arena bytes the slot holds at the end (rows × layers × (KV row + indexer key)).
    pub kv_bytes: u64,
}

impl RequestRecord {
    /// One JSON object (no trailing newline).
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(768);
        let q = |s: &mut String, name: &str, q: &Quantiles| {
            let _ =
                write!(s, ",\"{name}\":{{\"count\":{},\"p50\":{},\"p95\":{},\"p99\":{},\"max\":{},\"mean\":{}}}", q.count, q.p50, q.p95, q.p99, q.max, q.mean);
        };
        let _ = write!(
            s,
            "{{\"type\":\"request\",\"request\":{},\"slot\":{},\"mode\":\"{}\",\"runtime_profile\":\"{}\",\"k_requested\":{},\"k_effective_max\":{},\"max_batch\":{},\
             \"prompt_tokens\":{},\"cached_tokens\":{},\"shared_prefix\":{},\"cache\":\"{}\",\"cache_loss\":{},\"queue_wait_us\":{},\
             \"restore_us\":{},\"prefill_us\":{},\"prefill_chunks\":[",
            self.request,
            self.slot,
            self.mode.name(),
            self.runtime_profile.name(),
            self.k_requested,
            self.k_effective_max,
            self.max_batch,
            self.prompt_tokens,
            self.cached_tokens,
            self.shared_prefix,
            self.cache.name(),
            self.loss.map_or_else(|| "null".into(), |l| l.json()),
            self.queue_wait_us,
            self.restore_us,
            self.prefill_us
        );
        for (i, c) in self.prefill_chunks.iter().enumerate() {
            let _ = write!(s, "{}{{\"start\":{},\"rows\":{},\"dur_us\":{}}}", if i > 0 { "," } else { "" }, c.start, c.rows, c.dur_us);
        }
        let _ = write!(s, "],\"ttft_us\":{},\"completion_tokens\":{},\"decode_steps\":{}", self.ttft_us, self.completion_tokens, self.decode_steps);
        q(&mut s, "step_us", &self.step_us);
        q(&mut s, "itl_us", &self.itl_us);
        let _ = write!(
            s,
            ",\"tpot_us\":{},\"mtp\":{{\"drafted\":{:?},\"accepted\":{:?}}},\"mean_a\":{},\"head_candidates\":{},\"finish\":\"{}\",\"kv_bytes\":{}}}",
            self.tpot_us,
            self.mtp_drafted,
            self.mtp_accepted,
            json_f64(self.mean_a),
            self.head_candidates,
            self.finish,
            self.kv_bytes
        );
        s
    }
}

/// A finite JSON number (`1.0` stays `1.0` so readers keep it a float).
fn json_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".into();
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') {
        s
    } else {
        format!("{s}.0")
    }
}

/// One record of the ring as a JSON object: a span, or the trace context of a request.
pub fn span_json(s: &Span) -> String {
    if let Some(c) = s.trace_context() {
        return format!(
            "{{\"type\":\"trace_parent\",\"t_us\":{},\"request\":{},\"trace_id\":\"{:032x}\",\"span_id\":\"{:016x}\",\"sampled\":{}}}",
            s.start_us, s.request, c.trace_id, c.span_id, c.sampled
        );
    }
    let mut o = format!(
        "{{\"type\":\"span\",\"kind\":\"{}\",\"t_us\":{},\"dur_us\":{},\"request\":{},\"slot\":{},\"mode\":\"{}\"",
        s.kind.name(),
        s.start_us,
        s.dur_us,
        s.request,
        s.slot,
        Mode::from_code(s.mode).name()
    );
    for (name, v) in s.fields() {
        let _ = match v {
            Field::Int(n) => write!(o, ",\"{name}\":{n}"),
            Field::Name(n) => write!(o, ",\"{name}\":\"{n}\""),
        };
    }
    o.push('}');
    o
}

/// Telemetry settings of an engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetryConfig {
    /// Default on. Off: the engine records nothing (the histograms stay empty).
    pub enabled: bool,
    /// Span ring entries (64 B each), rounded up to a power of two.
    pub ring_capacity: usize,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        TelemetryConfig { enabled: true, ring_capacity: 1 << 14 }
    }
}

/// State-pool gauges (bytes unless named otherwise).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateGauges {
    pub kv_used: u64,
    pub kv_reserved: u64,
    pub ring: u64,
    pub checkpoints: u64,
    pub checkpoint_count: u64,
    pub slots_leased: u64,
    /// Retained checkpoints by why they are kept: tail, turn, anchor (they add up to `checkpoint_count`).
    pub checkpoint_kinds: [u64; 3],
}

/// The telemetry of one engine. Shared (`Arc`) between the engine thread (writer) and readers.
#[derive(Debug)]
pub struct Telemetry {
    epoch: Instant,
    epoch_unix_us: u64,
    enabled: bool,
    /// The engine's runtime profile; `None` for telemetry that belongs to no engine.
    runtime_profile: Option<ProfileResolution>,
    pub ring: SpanRing,
    /// Totals that move with every step; the engine's thread writes them, if telemetry is enabled.
    pub live: LiveCounters,
    pub queue_wait: Histogram,
    pub restore: Histogram,
    pub prefill_chunk: Histogram,
    pub prefill: Histogram,
    ttft: [Histogram; 3],
    pub itl: Histogram,
    pub decode_step: Histogram,
    pub batch_step: Histogram,
    pub tpot: Histogram,
    pub batch_size: Histogram,
    /// Server- or client-side gaps between SSE events.
    pub sse_gap: Histogram,
    requests: [AtomicU64; 3],
    lookups: [AtomicU64; 3],
    /// Prompt tokens that were read, and requests that lost any, by [`LossReason`].
    read_tokens: [AtomicU64; LossReason::COUNT],
    losses: [AtomicU64; LossReason::COUNT],
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    mtp_drafted: [AtomicU64; MTP_POSITIONS],
    mtp_accepted: [AtomicU64; MTP_POSITIONS],
    by_shape: ShapeTable,
    decode_steps: AtomicU64,
    committed_tokens: AtomicU64,
    head_candidates: AtomicU64,
    /// Tokens' heads: `[screen, full]`.
    head_steps: [AtomicU64; 2],
    head_fallbacks: [AtomicU64; 2],
    head_audits: AtomicU64,
    head_audit_disagreements: AtomicU64,
    /// Sampling sites: `[graph, host]`.
    sampler_steps: [AtomicU64; 2],
    redrawn: AtomicU64,
    state: [AtomicU64; 9],
    records: OnceLock<Sender<RequestRecord>>,
    /// The trace exporter's records. Bounded: a full channel drops the record.
    trace_records: OnceLock<SyncSender<RequestRecord>>,
    records_dropped: AtomicU64,
    panics: [AtomicU64; 3],
    pub trace_export: TraceExport,
    /// What the spans say about pauses and smoothness, up to where the last page read them. No thread of the engine's comes here.
    pauses: Mutex<pauses::Follower>,
    /// Gauges the embedding binary sets at start-up (cold-start stages, weight bytes by tier).
    startup: Mutex<Vec<StartupGauge>>,
    sources: Sources,
}

/// Writes series of its own to a page of `/metrics`, whole ones with their `sparkplug_` names.
pub type MetricsSource = Box<dyn Fn(&mut String) + Send + Sync>;

#[derive(Default)]
struct Sources(Mutex<Vec<MetricsSource>>);

impl std::fmt::Debug for Sources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} sources", self.0.lock().unwrap_or_else(|e| e.into_inner()).len())
    }
}

/// One gauge sample set by [`Telemetry::set_gauge`].
#[derive(Debug, Clone, PartialEq)]
pub struct StartupGauge {
    /// Series name without the `sparkplug_` prefix.
    pub name: &'static str,
    pub help: &'static str,
    /// The label set as rendered, `{stage="map"}`, or empty.
    pub labels: String,
    pub value: f64,
}

impl Default for Telemetry {
    fn default() -> Self {
        Telemetry::new(TelemetryConfig::default())
    }
}

impl Telemetry {
    pub fn new(cfg: TelemetryConfig) -> Telemetry {
        let step = || Histogram::new(STEP_BUCKETS_US);
        let lat = || Histogram::new(LATENCY_BUCKETS_US);
        Telemetry {
            epoch: Instant::now(),
            epoch_unix_us: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0),
            enabled: cfg.enabled,
            runtime_profile: None,
            ring: SpanRing::new(if cfg.enabled { cfg.ring_capacity } else { 2 }),
            live: LiveCounters::default(),
            queue_wait: lat(),
            restore: lat(),
            prefill_chunk: lat(),
            prefill: lat(),
            ttft: [lat(), lat(), lat()],
            itl: step(),
            decode_step: step(),
            batch_step: step(),
            tpot: step(),
            batch_size: Histogram::new(BATCH_BUCKETS),
            sse_gap: step(),
            requests: Default::default(),
            lookups: Default::default(),
            read_tokens: Default::default(),
            losses: Default::default(),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            mtp_drafted: Default::default(),
            mtp_accepted: Default::default(),
            by_shape: ShapeTable::new(cfg.enabled),
            decode_steps: AtomicU64::new(0),
            committed_tokens: AtomicU64::new(0),
            head_candidates: AtomicU64::new(0),
            head_steps: Default::default(),
            head_fallbacks: Default::default(),
            head_audits: AtomicU64::new(0),
            head_audit_disagreements: AtomicU64::new(0),
            sampler_steps: Default::default(),
            redrawn: AtomicU64::new(0),
            state: Default::default(),
            records: OnceLock::new(),
            trace_records: OnceLock::new(),
            records_dropped: AtomicU64::new(0),
            panics: Default::default(),
            trace_export: TraceExport::default(),
            pauses: Default::default(),
            startup: Mutex::new(Vec::new()),
            sources: Sources::default(),
        }
    }

    /// Adds what a part of the engine counts for itself (the RAM tier, the SSD prefix cache) to every
    /// page from here on, after the engine's own series. Like [`Telemetry::set_gauge`], whether or
    /// not telemetry is enabled.
    pub fn add_source(&self, source: MetricsSource) {
        self.sources.0.lock().unwrap_or_else(|e| e.into_inner()).push(source);
    }

    /// Sets a gauge that is rendered with the engine's series: what start-up measured once and
    /// the engine cannot know (`cold_start_seconds{stage=…}`, `weights_bytes{residency=…}`). A
    /// sample with the same name and labels is replaced. Recorded whether or not telemetry is
    /// enabled: it costs nothing per request.
    pub fn set_gauge(&self, name: &'static str, help: &'static str, labels: &str, value: f64) {
        let mut g = self.startup.lock().unwrap_or_else(|e| e.into_inner());
        match g.iter_mut().find(|x| x.name == name && x.labels == labels) {
            Some(x) => x.value = value,
            None => g.push(StartupGauge { name, help, labels: labels.to_string(), value }),
        }
    }

    /// The gauges set by [`Telemetry::set_gauge`], in the order they were first set.
    pub fn gauges(&self) -> Vec<StartupGauge> {
        self.startup.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Labels this telemetry with the engine's runtime profile (ADR-011): the `runtime_profile`
    /// series of `/metrics` and the header line of the flight recorder. A label, not a measurement:
    /// it is reported with telemetry off too.
    pub fn with_runtime_profile(mut self, profile: ProfileResolution) -> Telemetry {
        self.runtime_profile = Some(profile);
        self
    }

    pub fn runtime_profile(&self) -> Option<ProfileResolution> {
        self.runtime_profile
    }

    /// Wall-clock time of the epoch, µs since the Unix epoch (for the JSONL header).
    pub fn epoch_unix_us(&self) -> u64 {
        self.epoch_unix_us
    }

    /// `t` as µs since the epoch.
    pub fn us(&self, t: Instant) -> u64 {
        t.saturating_duration_since(self.epoch).as_micros() as u64
    }

    pub fn now_us(&self) -> u64 {
        self.us(Instant::now())
    }

    /// Pushes a span measured from `start` for `dur`.
    #[allow(clippy::too_many_arguments)]
    pub fn span(&self, kind: SpanKind, mode: Mode, request: u64, slot: u32, start: Instant, dur: Duration, args: [u64; 4]) {
        if self.enabled {
            self.ring.push(&Span { kind, mode: mode as u8, slot, request, start_us: self.us(start), dur_us: dur.as_micros() as u64, args });
        }
    }

    /// One decode step of one slot, whose drafts, if any, are the MTP drafter's.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, mode: Mode, request: u64, slot: u32, start: Instant, dur: Duration, position: u64, shape: StepShapeWord, candidates: u64) {
        let source = if shape.k > 0 { DraftSource::Mtp } else { DraftSource::None };
        self.step_from(source, mode, request, slot, start, dur, position, shape, candidates);
    }

    /// One decode step of one slot, with who proposed its `shape.k` drafts and what it had to wait for. The
    /// `mtp_*` counters take the MTP drafter's only.
    #[allow(clippy::too_many_arguments)]
    pub fn step_from(
        &self,
        note: impl Into<StepNote>,
        mode: Mode,
        request: u64,
        slot: u32,
        start: Instant,
        dur: Duration,
        position: u64,
        shape: StepShapeWord,
        candidates: u64,
    ) {
        if !self.enabled {
            return;
        }
        let note = note.into();
        let (source, us) = (note.source, dur.as_micros() as u64);
        self.span(SpanKind::DecodeStep, mode, request, slot, start, dur, [position, shape.pack(), candidates, note.pack()]);
        self.decode_step.observe(us);
        self.by_shape.observe(source, shape, us);
        self.decode_steps.fetch_add(1, Relaxed);
        self.committed_tokens.fetch_add(1 + shape.n_acc as u64, Relaxed);
        if source == DraftSource::Mtp {
            let (d, a) = mtp_observe(shape.k, shape.n_acc);
            for p in 0..MTP_POSITIONS {
                self.mtp_drafted[p].fetch_add(d[p] as u64, Relaxed);
                self.mtp_accepted[p].fetch_add(a[p] as u64, Relaxed);
            }
        }
    }

    /// The head that produced the tokens of a step, the first token's included: the Q2 screen with
    /// the exact rescore of its `candidates`, or the full head.
    pub fn head_step(&self, screened: bool, candidates: u64) {
        if self.enabled {
            self.head_steps[!screened as usize].fetch_add(1, Relaxed);
            self.head_candidates.fetch_add(candidates, Relaxed);
        }
    }

    /// A screened step redone with the full head.
    pub fn head_fallback(&self, reason: HeadFallback) {
        if self.enabled {
            self.head_fallbacks[reason as usize].fetch_add(1, Relaxed);
        }
    }

    /// A screened step checked against the full head.
    pub fn head_audit(&self, disagreed: bool) {
        if self.enabled {
            self.head_audits.fetch_add(1, Relaxed);
            self.head_audit_disagreements.fetch_add(disagreed as u64, Relaxed);
        }
    }

    /// Where the tokens of a step (or the first token) were sampled.
    pub fn sampler_step(&self, host: bool) {
        if self.enabled {
            self.sampler_steps[host as usize].fetch_add(1, Relaxed);
        }
    }

    /// Tokens drawn again because a constraint did not allow the first one (ADR-015): `EngineStats::redrawn`.
    pub fn redrawn(&self, tokens: u64) {
        if self.enabled {
            self.redrawn.fetch_add(tokens, Relaxed);
        }
    }

    /// The decode steps of one engine tick, over `batch` decoding slots.
    pub fn batch(&self, start: Instant, dur: Duration, batch: u32, graph_batch: u32, k: u8) {
        if !self.enabled || batch == 0 {
            return;
        }
        self.span(SpanKind::BatchStep, Mode::of(k, false), 0, 0, start, dur, [batch as u64, graph_batch as u64, k as u64, 0]);
        self.batch_step.observe(dur.as_micros() as u64);
        self.batch_size.observe(batch as u64);
    }

    /// A gap between two token events of one request, engine side.
    pub fn itl(&self, us: u64) {
        if self.enabled {
            self.itl.observe(us);
        }
    }

    /// Notes that `request` belongs to a trace of its caller. For the thread that submits it,
    /// before the engine can see it, so that the note comes before the request's spans.
    pub fn trace_parent(&self, request: u64, caller: TraceContext) {
        self.span(SpanKind::TraceParent, Mode::default(), request, 0, Instant::now(), Duration::ZERO, caller.to_args());
    }

    /// Folds a finished request into the counters and hands it to the readers of the records: the
    /// trace exporter and the flight recorder, if any. Waits for neither.
    pub fn finish_request(&self, r: RequestRecord) {
        if !self.enabled {
            return;
        }
        self.requests[r.mode as usize].fetch_add(1, Relaxed);
        self.lookups[r.cache as usize].fetch_add(1, Relaxed);
        if let Some(loss) = &r.loss {
            self.read_tokens.iter().zip(loss.tokens).for_each(|(sum, n)| _ = sum.fetch_add(n as u64, Relaxed));
            self.losses[loss.reason() as usize].fetch_add(1, Relaxed);
        }
        self.prompt_tokens.fetch_add(r.prompt_tokens as u64, Relaxed);
        self.cached_tokens.fetch_add(r.cached_tokens as u64, Relaxed);
        self.queue_wait.observe(r.queue_wait_us);
        self.restore.observe(r.restore_us);
        self.prefill.observe(r.prefill_us);
        if r.ttft_us > 0 {
            self.ttft[r.cache as usize].observe(r.ttft_us);
        }
        if r.completion_tokens > 1 {
            self.tpot.observe(r.tpot_us);
        }
        if let Some(tx) = self.trace_records.get() {
            if tx.try_send(r.clone()).is_err() {
                self.records_dropped.fetch_add(1, Relaxed);
            }
        }
        if let Some(tx) = self.records.get() {
            if tx.send(r).is_err() {
                self.records_dropped.fetch_add(1, Relaxed);
            }
        }
    }

    pub fn set_state(&self, g: StateGauges) {
        let [tail, turn, anchor] = g.checkpoint_kinds;
        for (slot, v) in self.state.iter().zip([g.kv_used, g.kv_reserved, g.ring, g.checkpoints, g.checkpoint_count, g.slots_leased, tail, turn, anchor]) {
            slot.store(v, Relaxed);
        }
    }

    pub fn state(&self) -> StateGauges {
        let s: Vec<u64> = self.state.iter().map(|x| x.load(Relaxed)).collect();
        StateGauges {
            kv_used: s[0],
            kv_reserved: s[1],
            ring: s[2],
            checkpoints: s[3],
            checkpoint_count: s[4],
            slots_leased: s[5],
            checkpoint_kinds: [s[6], s[7], s[8]],
        }
    }

    /// Connects the flight recorder's channel; only one recorder per engine.
    pub(crate) fn attach(&self, tx: Sender<RequestRecord>) -> bool {
        self.records.set(tx).is_ok()
    }

    /// The records of finished requests for a trace exporter, which reads their spans from
    /// [`Telemetry::ring`]: a request's are all there when its record is. At most `unread` records
    /// wait; the engine drops the next one rather than wait for room. `None` when an exporter has
    /// them already.
    pub fn attach_exporter(&self, unread: usize) -> Option<Receiver<RequestRecord>> {
        let (tx, rx) = std::sync::mpsc::sync_channel(unread);
        self.trace_records.set(tx).is_ok().then_some(rx)
    }

    pub fn requests_by_mode(&self, m: Mode) -> u64 {
        self.requests[m as usize].load(Relaxed)
    }
    pub fn lookups(&self, o: CacheOutcome) -> u64 {
        self.lookups[o as usize].load(Relaxed)
    }

    /// Prompt tokens that were read for this reason, [`RequestRecord::loss`].
    pub fn read_tokens(&self, r: LossReason) -> u64 {
        self.read_tokens[r as usize].load(Relaxed)
    }

    /// Requests that lost the most for this reason.
    pub fn losses(&self, r: LossReason) -> u64 {
        self.losses[r as usize].load(Relaxed)
    }
    pub fn ttft(&self, o: CacheOutcome) -> &Histogram {
        &self.ttft[o as usize]
    }
    pub fn cached_tokens_total(&self) -> u64 {
        self.cached_tokens.load(Relaxed)
    }
    pub fn prompt_tokens_total(&self) -> u64 {
        self.prompt_tokens.load(Relaxed)
    }
    /// Lookups that restored anything ÷ all lookups.
    pub fn lookup_hit_ratio(&self) -> f64 {
        let n: u64 = CacheOutcome::ALL.iter().map(|&o| self.lookups(o)).sum();
        if n == 0 {
            return 0.0;
        }
        (self.lookups(CacheOutcome::Repeat) + self.lookups(CacheOutcome::Continuation)) as f64 / n as f64
    }
    pub fn mtp_drafted(&self, pos: usize) -> u64 {
        self.mtp_drafted[pos].load(Relaxed)
    }
    pub fn mtp_accepted(&self, pos: usize) -> u64 {
        self.mtp_accepted[pos].load(Relaxed)
    }
    /// Tokens committed per decode step over the engine's life (`mean_a`).
    pub fn mean_accepted_tokens(&self) -> f64 {
        let n = self.decode_steps.load(Relaxed);
        if n == 0 {
            0.0
        } else {
            self.committed_tokens.load(Relaxed) as f64 / n as f64
        }
    }
    /// The long pauses of the streams so far, by cause. Reads what the ring has since the last call, so whoever wants
    /// them all asks before it has gone round once; [`PauseTotals::spans_lost`] says what was missed.
    pub fn pauses(&self) -> PauseTotals {
        self.follower().follow(&self.ring)
    }

    fn follower(&self) -> MutexGuard<'_, pauses::Follower> {
        self.pauses.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Decode steps by streams, K and draft source, for the shapes that ran.
    pub fn steps_by_shape(&self) -> Vec<ShapeSteps> {
        self.by_shape.steps()
    }
    pub fn records_dropped(&self) -> u64 {
        self.records_dropped.load(Relaxed)
    }

    /// A thread panicked. Counted whether or not telemetry is enabled. The engine reports its own; whoever
    /// installs a panic hook reports the others.
    pub fn panicked(&self, at: PanicSite) {
        self.panics[at as usize].fetch_add(1, Relaxed);
    }
    pub fn panics(&self, at: PanicSite) -> u64 {
        self.panics[at as usize].load(Relaxed)
    }
    /// Steps (and first tokens) whose tokens came from the screened head, or from the full head.
    pub fn head_steps(&self, screened: bool) -> u64 {
        self.head_steps[!screened as usize].load(Relaxed)
    }
    pub fn head_fallbacks(&self, reason: HeadFallback) -> u64 {
        self.head_fallbacks[reason as usize].load(Relaxed)
    }
    /// `(audited steps, those that disagreed with the full head)`.
    pub fn head_audits(&self) -> (u64, u64) {
        (self.head_audits.load(Relaxed), self.head_audit_disagreements.load(Relaxed))
    }
    pub fn head_candidates(&self) -> u64 {
        self.head_candidates.load(Relaxed)
    }
    /// Steps (and first tokens) sampled on the host, or in the graph.
    pub fn sampler_steps(&self, host: bool) -> u64 {
        self.sampler_steps[host as usize].load(Relaxed)
    }

    /// Tokens drawn again because a constraint did not allow the first one.
    pub fn redrawn_tokens(&self) -> u64 {
        self.redrawn.load(Relaxed)
    }

    /// Prometheus text exposition (format 0.0.4) of every series, `sparkplug_` prefixed.
    pub fn render_prometheus(&self, out: &mut String) {
        gauge(out, "telemetry_enabled", "1 when the engine records telemetry (default on).", &[(String::new(), (self.enabled as u8).to_string())]);
        if let Some(p) = self.runtime_profile {
            let line = |r: ResolvedProfile| {
                (format!("{{runtime_profile=\"{}\",requested=\"{}\"}}", r.name(), p.requested.name()), ((r == p.resolved) as u8).to_string())
            };
            gauge(out, "runtime_profile", "Runtime profile of the engine (ADR-011): 1 on the profile it runs.", &ResolvedProfile::ALL.map(line));
        }
        histogram_header(out, "queue_wait_seconds", "Time from submit to admission.");
        render_hist(out, "queue_wait_seconds", "", &self.queue_wait.snapshot(), true);
        histogram_header(out, "restore_seconds", "Prefix-cache lookup and restore.");
        render_hist(out, "restore_seconds", "", &self.restore.snapshot(), true);
        histogram_header(out, "prefill_chunk_seconds", "One eager prefill pass (≤ 8,192 rows).");
        render_hist(out, "prefill_chunk_seconds", "", &self.prefill_chunk.snapshot(), true);
        histogram_header(out, "prefill_seconds", "All prefill passes of a request.");
        render_hist(out, "prefill_seconds", "", &self.prefill.snapshot(), true);
        histogram_header(out, "ttft_seconds", "Submit to first token, by prefix-cache outcome.");
        for o in CacheOutcome::ALL {
            render_hist(out, "ttft_seconds", &format!("cache=\"{}\"", o.name()), &self.ttft(o).snapshot(), true);
        }
        histogram_header(out, "itl_seconds", "Engine-side gap between consecutive token events of a request.");
        render_hist(out, "itl_seconds", "", &self.itl.snapshot(), true);
        histogram_header(out, "decode_step_seconds", "One decode step of one slot.");
        render_hist(out, "decode_step_seconds", "", &self.decode_step.snapshot(), true);
        histogram_header(out, "batch_step_seconds", "The decode steps of one engine tick, over every decoding slot.");
        render_hist(out, "batch_step_seconds", "", &self.batch_step.snapshot(), true);
        self.by_shape.render(out);
        histogram_header(out, "tpot_seconds", "Mean time per output token after the first, per request.");
        render_hist(out, "tpot_seconds", "", &self.tpot.snapshot(), true);
        histogram_header(out, "batch_size", "Decoding slots per engine tick.");
        render_hist(out, "batch_size", "", &self.batch_size.snapshot(), false);
        {
            let mut follower = self.follower();
            follower.follow(&self.ring).render(out);
            follower.smoothness.render(self.now_us(), out);
        }
        histogram_header(out, "sse_event_gap_seconds", "Gap between consecutive SSE events of a stream.");
        render_hist(out, "sse_event_gap_seconds", "", &self.sse_gap.snapshot(), true);
        counter(
            out,
            "requests_by_mode_total",
            "Finished requests by measurement mode.",
            &Mode::ALL.map(|m| (format!("{{mode=\"{}\"}}", m.name()), self.requests_by_mode(m))),
        );
        counter(
            out,
            "prefix_cache_lookups_total",
            "Prefix-cache lookups by outcome.",
            &CacheOutcome::ALL.map(|o| (format!("{{result=\"{}\"}}", o.name()), self.lookups(o))),
        );
        let label = |r: LossReason| format!("{{reason=\"{}\"}}", r.name());
        counter(
            out,
            "prefix_cache_read_tokens_total",
            "Prompt tokens that finished requests read and did not restore, by why; without the last token of each prompt.",
            &LossReason::ALL.map(|r| (label(r), self.read_tokens(r))),
        );
        counter(
            out,
            "prefix_cache_losses_total",
            "Finished requests that read tokens the prefix cache has or had, by the reason that cost the most tokens.",
            &LossReason::LOST.map(|r| (label(r), self.losses(r))),
        );
        gauge(out, "prefix_cache_hit_ratio", "Lookups that restored a prefix ÷ all lookups.", &[(String::new(), format!("{}", self.lookup_hit_ratio()))]);
        let tok_ratio = if self.prompt_tokens_total() == 0 { 0.0 } else { self.cached_tokens_total() as f64 / self.prompt_tokens_total() as f64 };
        gauge(out, "prefix_cache_token_hit_ratio", "Cached prompt tokens ÷ prompt tokens.", &[(String::new(), format!("{tok_ratio}"))]);
        let pos = |f: &dyn Fn(usize) -> u64| (0..MTP_POSITIONS).map(|p| (format!("{{position=\"{p}\"}}"), f(p))).collect::<Vec<_>>();
        counter(out, "mtp_drafted_total", "Draft tokens of the MTP drafter verified, by draft position.", &pos(&|p| self.mtp_drafted(p)));
        counter(out, "mtp_accepted_total", "Draft tokens of the MTP drafter accepted, by draft position.", &pos(&|p| self.mtp_accepted(p)));
        gauge(
            out,
            "mean_accepted_tokens",
            "Tokens committed per decode step (mean_a; 1 at K = 0).",
            &[(String::new(), format!("{}", self.mean_accepted_tokens()))],
        );
        counter(
            out,
            "head_steps_total",
            "Steps by the head that produced their tokens.",
            &[("{mode=\"screen\"}".into(), self.head_steps(true)), ("{mode=\"full\"}".into(), self.head_steps(false))],
        );
        counter(
            out,
            "head_rescore_candidates_total",
            "Candidates the head screen sent to the exact rescore.",
            &[(String::new(), self.head_candidates.load(Relaxed))],
        );
        counter(
            out,
            "head_screen_fallback_total",
            "Screened steps redone with the full head, by reason.",
            &HeadFallback::ALL.map(|r| (format!("{{reason=\"{}\"}}", r.name()), self.head_fallbacks(r))),
        );
        let (audits, disagreements) = self.head_audits();
        counter(out, "head_audits_total", "Screened steps checked against the full head.", &[(String::new(), audits)]);
        counter(out, "head_audit_disagreements_total", "Audited steps whose tokens the full head does not sample.", &[(String::new(), disagreements)]);
        counter(
            out,
            "sampler_steps_total",
            "Steps by where their tokens were sampled.",
            &[("{site=\"graph\"}".into(), self.sampler_steps(false)), ("{site=\"host\"}".into(), self.sampler_steps(true))],
        );
        counter(
            out,
            "constraint_redrawn_total",
            "Tokens drawn again because a constraint did not allow the first one.",
            &[(String::new(), self.redrawn_tokens())],
        );
        let one = |c: &AtomicU64| [(String::new(), c.load(Relaxed))];
        counter(out, "constraint_masks_total", "Masks that constraints made, one for each row of a window.", &one(&self.live.masks));
        let _ = writeln!(
            out,
            "# HELP sparkplug_constraint_mask_seconds_total Time that making them took, added up over the threads that did.\n# TYPE sparkplug_constraint_mask_seconds_total counter\nsparkplug_constraint_mask_seconds_total {}",
            self.live.mask_ns.load(Relaxed) as f64 / 1e9
        );
        counter(out, "decode_tokens_total", "Tokens emitted, counted step by step.", &one(&self.live.decode_tokens));
        counter(out, "prefill_rows_total", "Rows of the prefill passes.", &one(&self.live.prefill_rows));
        counter(out, "router_routes_total", "Routes the trunk's routers kept in decode steps.", &one(&self.live.routes));
        counter(out, "router_rows_total", "Rows of the decode steps × MoE blocks of the trunk.", &one(&self.live.routed_rows));
        counter(out, "panics_total", "Panics by where they happened.", &PanicSite::ALL.map(|p| (format!("{{where=\"{}\"}}", p.name()), self.panics(p))));
        let g = self.state();
        gauge(
            out,
            "state_bytes",
            "State-pool memory by kind.",
            &[
                ("{kind=\"kv_used\"}".into(), g.kv_used.to_string()),
                ("{kind=\"kv_reserved\"}".into(), g.kv_reserved.to_string()),
                ("{kind=\"gdp_ring\"}".into(), g.ring.to_string()),
                ("{kind=\"checkpoints\"}".into(), g.checkpoints.to_string()),
            ],
        );
        gauge(
            out,
            "checkpoints",
            "Retained GDP checkpoints by why they are kept.",
            &["tail", "turn", "anchor"].map(|k| format!("{{kind=\"{k}\"}}")).into_iter().zip(g.checkpoint_kinds.map(|n| n.to_string())).collect::<Vec<_>>(),
        );
        gauge(out, "slots_leased", "Slots held by active requests.", &[(String::new(), g.slots_leased.to_string())]);
        if let Some(m) = MemInfo::read() {
            gauge(
                out,
                "unified_memory_bytes",
                "Unified memory of the machine (/proc/meminfo).",
                &[
                    ("{kind=\"total\"}".into(), m.total.to_string()),
                    ("{kind=\"available\"}".into(), m.available.to_string()),
                    ("{kind=\"page_cache\"}".into(), m.page_cache.to_string()),
                    ("{kind=\"dirty\"}".into(), m.dirty.to_string()),
                    ("{kind=\"anonymous\"}".into(), m.anonymous.to_string()),
                    ("{kind=\"committed\"}".into(), m.committed.to_string()),
                    ("{kind=\"swap_used\"}".into(), m.swap_used.to_string()),
                ],
            );
        }
        if let Some(m) = ProcessMemory::read() {
            gauge(
                out,
                "process_memory_bytes",
                "Memory of this process without the device's (/proc/self/status): what it has allocated, and which pages it holds.",
                &[
                    ("{kind=\"committed\"}".into(), m.committed.to_string()),
                    ("{kind=\"anonymous\"}".into(), m.anonymous.to_string()),
                    ("{kind=\"file\"}".into(), m.file.to_string()),
                    ("{kind=\"swap\"}".into(), m.swap.to_string()),
                ],
            );
        }
        counter(out, "telemetry_spans_total", "Spans written to the flight-recorder ring.", &[(String::new(), self.ring.written())]);
        counter(
            out,
            "telemetry_records_dropped_total",
            "Finished requests a reader of the records (flight recorder, trace exporter) did not take.",
            &[(String::new(), self.records_dropped())],
        );
        let x = &self.trace_export;
        counter(
            out,
            "trace_export_spans_total",
            "Spans of exported traces by what became of them.",
            &[("{result=\"accepted\"}".into(), x.accepted()), ("{result=\"rejected\"}".into(), x.rejected()), ("{result=\"dropped\"}".into(), x.dropped())],
        );
        counter(out, "trace_export_failures_total", "Attempts to reach the trace collector that failed.", &[(String::new(), x.failures())]);
        let startup = self.gauges();
        let mut names: Vec<&'static str> = Vec::new();
        for g in &startup {
            if !names.contains(&g.name) {
                names.push(g.name);
            }
        }
        for name in names {
            let lines: Vec<(String, String)> = startup.iter().filter(|g| g.name == name).map(|g| (g.labels.clone(), format!("{}", g.value))).collect();
            let help = startup.iter().find(|g| g.name == name).map_or("", |g| g.help);
            gauge(out, name, help, &lines);
        }
        for source in self.sources.0.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            source(out);
        }
    }
}

/// `lines`: labels in braces, or none, and values.
fn gauge(out: &mut String, name: &str, help: &str, lines: &[(String, String)]) {
    let _ = writeln!(out, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} gauge");
    for (labels, v) in lines {
        let _ = writeln!(out, "sparkplug_{name}{labels} {v}");
    }
}

fn counter(out: &mut String, name: &str, help: &str, lines: &[(String, u64)]) {
    let _ = writeln!(out, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} counter");
    for (labels, v) in lines {
        let _ = writeln!(out, "sparkplug_{name}{labels} {v}");
    }
}

fn histogram_header(out: &mut String, name: &str, help: &str) {
    let _ = writeln!(out, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} histogram");
}

/// One histogram series; `seconds` converts µs bounds and sums to seconds.
fn render_hist(out: &mut String, name: &str, labels: &str, s: &HistSnapshot, seconds: bool) {
    let fmt = |v: u64| if seconds { us_to_secs(v) } else { v.to_string() };
    let sep = if labels.is_empty() { "" } else { "," };
    let mut cum = 0;
    for (i, b) in s.bounds.iter().enumerate() {
        cum += s.counts[i];
        let _ = writeln!(out, "sparkplug_{name}_bucket{{{labels}{sep}le=\"{}\"}} {cum}", fmt(*b));
    }
    cum += s.counts[s.bounds.len()];
    let _ = writeln!(out, "sparkplug_{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {cum}");
    let l = if labels.is_empty() { String::new() } else { format!("{{{labels}}}") };
    let _ = writeln!(out, "sparkplug_{name}_sum{l} {}", fmt(s.sum));
    let _ = writeln!(out, "sparkplug_{name}_count{l} {}", s.count);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_tags_keep_lossless_k0_apart() {
        assert_eq!(Mode::of(0, false), Mode::LosslessK0);
        assert_eq!(Mode::of(2, false), Mode::Speculative);
        assert_eq!(Mode::of(0, true), Mode::Lossy);
        assert_eq!(Mode::of(2, true), Mode::Lossy, "lossy dominates");
        assert_eq!(Mode::ALL.map(Mode::name), ["lossless_k0", "speculative", "lossy"]);
        assert_eq!(Mode::default(), Mode::LosslessK0);
    }

    #[test]
    fn cache_outcomes_separate_repeat_from_continuation() {
        assert_eq!(CacheOutcome::classify(0, 300, 200), CacheOutcome::Miss);
        assert_eq!(CacheOutcome::classify(192, 200, 200), CacheOutcome::Repeat);
        assert_eq!(CacheOutcome::classify(192, 205, 200), CacheOutcome::Repeat, "history longer than the prompt");
        assert_eq!(CacheOutcome::classify(128, 150, 170), CacheOutcome::Continuation);
    }

    #[test]
    fn mtp_counts_drafts_and_acceptances_by_position() {
        assert_eq!(mtp_observe(0, 0), ([0; 7], [0; 7]));
        assert_eq!(mtp_observe(2, 0), ([1, 1, 0, 0, 0, 0, 0], [0; 7]));
        assert_eq!(mtp_observe(2, 1), ([1, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]));
        assert_eq!(mtp_observe(1, 1), ([1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]));
        assert_eq!(mtp_observe(7, 5), ([1; 7], [1, 1, 1, 1, 1, 0, 0]));
    }

    #[test]
    fn steps_feed_mean_a_and_the_mtp_counters() {
        let t = Telemetry::default();
        let now = Instant::now();
        let shape = |k, n_acc| StepShapeWord { batch: 1, graph_batch: 1, k, rows: 1 + k, n_emit: 1 + n_acc, n_acc };
        t.step(Mode::Speculative, 1, 0, now, Duration::from_micros(9_000), 10, shape(2, 2), 5);
        t.step(Mode::Speculative, 1, 0, now, Duration::from_micros(9_000), 13, shape(2, 0), 0);
        assert_eq!(t.mean_accepted_tokens(), 2.0, "(3 + 1) / 2");
        assert_eq!((t.mtp_drafted(0), t.mtp_drafted(1), t.mtp_accepted(0), t.mtp_accepted(1)), (2, 2, 1, 1));
        assert_eq!(t.decode_step.snapshot().count, 2);
        assert_eq!(t.ring.written(), 2);
        // A host drafter's window commits tokens and says nothing about the MTP drafter.
        t.step(Mode::Speculative, 1, 0, now, Duration::from_micros(9_000), 14, StepShapeWord { rows: 8, ..shape(0, 4) }, 0);
        assert_eq!(t.mean_accepted_tokens(), 3.0, "(3 + 1 + 5) / 3");
        assert_eq!((t.mtp_drafted(0), t.mtp_drafted(1), t.mtp_accepted(0), t.mtp_accepted(1)), (2, 2, 1, 1));
    }

    /// Drafts of the host move the step and token counts, and say nothing about the MTP drafter.
    #[test]
    fn a_step_counts_for_the_source_of_its_drafts() {
        let t = Telemetry::default();
        let shape = |k, n_acc| StepShapeWord { batch: 1, graph_batch: 1, k, rows: 1 + k, n_emit: 1 + n_acc, n_acc };
        let step = |source, s| t.step_from(source, Mode::Speculative, 1, 0, Instant::now(), Duration::from_micros(20_000), 10, s, 0);
        step(DraftSource::Lookup, shape(5, 4));
        step(DraftSource::Mtp, shape(2, 1));
        assert_eq!((0..MTP_POSITIONS).map(|p| t.mtp_drafted(p)).collect::<Vec<_>>(), [1, 1, 0, 0, 0, 0, 0]);
        assert_eq!((0..MTP_POSITIONS).map(|p| t.mtp_accepted(p)).collect::<Vec<_>>(), [1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(t.mean_accepted_tokens(), 3.5, "(5 + 2) / 2");
        let by = t.steps_by_shape();
        assert_eq!(
            by.iter().map(|s| (s.k, s.source, s.accepted)).collect::<Vec<_>>(),
            [(2, DraftSource::Mtp, [1, 0, 0, 0, 0, 0, 0]), (5, DraftSource::Lookup, [1, 1, 1, 1, 0, 0, 0])]
        );
        let mut spans = vec![];
        t.ring.read_from(&mut 0, &mut spans);
        assert!(span_json(&spans[0]).ends_with("\"source\":\"lookup\"}") && span_json(&spans[1]).ends_with("\"source\":\"mtp\"}"));
    }

    #[test]
    fn disabled_telemetry_records_nothing() {
        let t = Telemetry::new(TelemetryConfig { enabled: false, ..Default::default() });
        t.step(Mode::LosslessK0, 1, 0, Instant::now(), Duration::from_micros(10), 0, StepShapeWord::default(), 0);
        t.finish_request(RequestRecord::default());
        t.itl(5);
        assert_eq!((t.ring.written(), t.decode_step.snapshot().count, t.requests_by_mode(Mode::LosslessK0), t.itl.snapshot().count), (0, 0, 0, 0));
    }

    #[test]
    fn request_records_are_json() {
        let r = RequestRecord {
            request: 7,
            mode: Mode::LosslessK0,
            prompt_tokens: 150,
            prefill_chunks: vec![ChunkRecord { start: 0, rows: 64, dur_us: 10 }, ChunkRecord { start: 64, rows: 86, dur_us: 12 }],
            mean_a: 1.0,
            itl_us: Quantiles::of(&[1, 2, 3]),
            finish: "length",
            ..Default::default()
        };
        let j = r.to_json();
        assert!(j.starts_with("{\"type\":\"request\",\"request\":7,") && j.ends_with('}'), "{j}");
        assert!(j.contains("\"mode\":\"lossless_k0\"") && j.contains("\"mean_a\":1.0") && j.contains("\"cache\":\"miss\""), "{j}");
        assert!(j.contains("\"mode\":\"lossless_k0\",\"runtime_profile\":\"moe\",\"k_requested\":0"), "the profile sits beside the mode tag: {j}");
        let dense = RequestRecord { runtime_profile: ResolvedProfile::Dense, ..Default::default() }.to_json();
        assert!(dense.contains("\"runtime_profile\":\"dense\""), "{dense}");
        assert!(j.contains("\"prefill_chunks\":[{\"start\":0,\"rows\":64,\"dur_us\":10},{\"start\":64,\"rows\":86,\"dur_us\":12}]"), "{j}");
        assert!(j.contains("\"itl_us\":{\"count\":3,\"p50\":2,\"p95\":3,\"p99\":3,\"max\":3,\"mean\":2}"), "{j}");
        assert!(j.contains("\"mtp\":{\"drafted\":[0, 0, 0, 0, 0, 0, 0],\"accepted\":[0, 0, 0, 0, 0, 0, 0]}"), "{j}");
        assert_eq!(json_f64(f64::NAN), "0.0");
        assert_eq!(json_f64(1.25), "1.25");
    }

    #[test]
    fn spans_are_json_with_kind_specific_fields() {
        let w = StepShapeWord { batch: 2, graph_batch: 2, k: 0, rows: 1, n_emit: 1, n_acc: 0 }.pack();
        let s = Span { kind: SpanKind::DecodeStep, mode: 0, slot: 1, request: 3, start_us: 100, dur_us: 9, args: [42, w, 0, 0] };
        assert_eq!(
            span_json(&s),
            "{\"type\":\"span\",\"kind\":\"decode_step\",\"t_us\":100,\"dur_us\":9,\"request\":3,\"slot\":1,\"mode\":\"lossless_k0\",\"position\":42,\"batch\":2,\"graph_batch\":2,\"k\":0,\"rows\":1,\"n_emit\":1,\"n_acc\":0,\"candidates\":0,\"source\":\"none\"}"
        );
    }

    #[test]
    fn the_first_and_the_last_span_of_a_request_are_json() {
        let span = |kind, dur_us, args| span_json(&Span { kind, mode: 0, slot: 0, request: 3, start_us: 100, dur_us, args });
        assert_eq!(
            span(SpanKind::Submitted, 0, [900, 256, 2, SUBMITTED_STREAM | SUBMITTED_LOGPROBS]),
            "{\"type\":\"span\",\"kind\":\"submitted\",\"t_us\":100,\"dur_us\":0,\"request\":3,\"slot\":0,\"mode\":\"lossless_k0\",\"prompt_tokens\":900,\"max_new_tokens\":256,\"k\":2,\"stream\":1,\"constrained\":0,\"logprobs\":1,\"ignore_eos\":0}"
        );
        assert_eq!(
            span(SpanKind::Finished, 9, [Ending::Rejected as u64, 0, 0, 0]),
            "{\"type\":\"span\",\"kind\":\"finished\",\"t_us\":100,\"dur_us\":9,\"request\":3,\"slot\":0,\"mode\":\"lossless_k0\",\"finish\":\"rejected\",\"completion_tokens\":0,\"cached_tokens\":0,\"kv_bytes\":0}"
        );
        for (code, e) in Ending::ALL.into_iter().enumerate() {
            assert_eq!((e as usize, Ending::from_code(code as u64)), (code, e));
        }
        assert_eq!(Ending::from_code(99), Ending::Failed, "an ending of a later version");
    }

    /// Panics are counted with telemetry off as well, and every place has its line from the start.
    #[test]
    fn panics_are_counted_by_where_they_happen() {
        let t = Telemetry::new(TelemetryConfig { enabled: false, ..Default::default() });
        t.panicked(PanicSite::Http);
        t.panicked(PanicSite::Http);
        t.panicked(PanicSite::Engine);
        assert_eq!(PanicSite::ALL.map(|p| t.panics(p)), [1, 2, 0]);
        let mut s = String::new();
        t.render_prometheus(&mut s);
        assert!(s.contains("# TYPE sparkplug_panics_total counter\nsparkplug_panics_total{where=\"engine\"} 1\nsparkplug_panics_total{where=\"http\"} 2\nsparkplug_panics_total{where=\"background\"} 0\n"), "{s}");
    }

    #[test]
    fn a_callers_trace_is_a_line_of_its_own_in_the_flight_record() {
        let t = Telemetry::default();
        let caller = TraceContext { trace_id: 0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736, span_id: 0x00f0_67aa_0ba9_02b7, sampled: true };
        t.trace_parent(7, caller);
        let mut spans = vec![];
        t.ring.read_from(&mut 0, &mut spans);
        assert_eq!(spans[0].trace_context(), Some(caller));
        assert_eq!(
            span_json(&Span { start_us: 100, ..spans[0] }),
            "{\"type\":\"trace_parent\",\"t_us\":100,\"request\":7,\"trace_id\":\"4bf92f3577b34da6a3ce929d0e0e4736\",\"span_id\":\"00f067aa0ba902b7\",\"sampled\":true}"
        );
    }

    /// A reader that never reads costs its own records, not the engine's time: `finish_request`
    /// would hang here if it waited for room.
    #[test]
    fn a_stuck_exporter_loses_records_and_holds_up_nobody() {
        let t = Telemetry::default();
        let rx = t.attach_exporter(4).unwrap();
        assert!(t.attach_exporter(4).is_none(), "one exporter per engine");
        for request in 0..1_000 {
            t.finish_request(RequestRecord { request, ..Default::default() });
        }
        assert_eq!((t.requests_by_mode(Mode::LosslessK0), t.records_dropped()), (1_000, 996));
        assert_eq!(rx.try_iter().map(|r| r.request).collect::<Vec<_>>(), [0, 1, 2, 3]);
        t.finish_request(RequestRecord { request: 1_000, ..Default::default() });
        assert_eq!(rx.try_recv().unwrap().request, 1_000, "room again");
        drop(rx);
        t.finish_request(RequestRecord::default());
        assert_eq!(t.records_dropped(), 997, "an exporter that is gone");
    }

    #[test]
    fn the_flight_recorder_and_an_exporter_both_get_every_record() {
        let t = Telemetry::default();
        let (tx, recorder) = std::sync::mpsc::channel();
        assert!(t.attach(tx));
        let exporter = t.attach_exporter(16).unwrap();
        (0..3).for_each(|request| t.finish_request(RequestRecord { request, ..Default::default() }));
        let ids = |rx: &Receiver<RequestRecord>| rx.try_iter().map(|r| r.request).collect::<Vec<_>>();
        assert_eq!((ids(&recorder), ids(&exporter), t.records_dropped()), (vec![0, 1, 2], vec![0, 1, 2], 0));
    }

    #[test]
    fn prometheus_histograms_are_cumulative_with_le_in_seconds() {
        let t = Telemetry::default();
        for us in [80, 450, 450, 12_000, 2_000_000] {
            t.itl(us);
        }
        let mut s = String::new();
        t.render_prometheus(&mut s);
        assert!(s.contains("sparkplug_itl_seconds_bucket{le=\"0.0001\"} 1\n"), "{s}");
        assert!(s.contains("sparkplug_itl_seconds_bucket{le=\"0.0005\"} 3\n"));
        assert!(s.contains("sparkplug_itl_seconds_bucket{le=\"0.012\"} 4\n"));
        assert!(s.contains("sparkplug_itl_seconds_bucket{le=\"1\"} 4\n"));
        assert!(s.contains("sparkplug_itl_seconds_bucket{le=\"+Inf\"} 5\n"));
        assert!(s.contains("sparkplug_itl_seconds_sum 2.01298\n"));
        assert!(s.contains("sparkplug_itl_seconds_count 5\n"));
        assert!(s.contains("sparkplug_ttft_seconds_bucket{cache=\"repeat\",le=\"0.234\"} 0\n"));
        assert!(s.contains("sparkplug_batch_size_bucket{le=\"8\"} 0\n"));
        // Every sample line is a sparkplug_ series with one value.
        for line in s.lines().filter(|l| !l.starts_with('#')) {
            assert!(line.starts_with("sparkplug_") && line.split(' ').count() == 2, "{line}");
        }
    }

    #[test]
    fn startup_gauges_render_once_per_series_and_replace_by_label() {
        let t = Telemetry::new(TelemetryConfig { enabled: false, ..TelemetryConfig::default() });
        let mut s = String::new();
        t.render_prometheus(&mut s);
        assert!(!s.contains("cold_start_seconds"), "nothing is rendered before start-up reports");
        t.set_gauge("cold_start_seconds", "Start-up time by stage.", "{stage=\"map\"}", 0.5);
        t.set_gauge("weights_bytes", "Weight bytes by residency tier.", "{residency=\"host\"}", 4096.0);
        t.set_gauge("cold_start_seconds", "Start-up time by stage.", "{stage=\"total\"}", 1.75);
        t.set_gauge("cold_start_seconds", "Start-up time by stage.", "{stage=\"map\"}", 0.25);
        assert_eq!(t.gauges().len(), 3, "the second map sample replaced the first");
        let mut s = String::new();
        t.render_prometheus(&mut s);
        assert_eq!(s.matches("# TYPE sparkplug_cold_start_seconds gauge").count(), 1);
        assert!(s.contains("sparkplug_cold_start_seconds{stage=\"map\"} 0.25\nsparkplug_cold_start_seconds{stage=\"total\"} 1.75\n"), "{s}");
        assert!(s.contains("# HELP sparkplug_weights_bytes Weight bytes by residency tier.\n# TYPE sparkplug_weights_bytes gauge\nsparkplug_weights_bytes{residency=\"host\"} 4096\n"));
        for line in s.lines().filter(|l| !l.starts_with('#')) {
            assert!(line.starts_with("sparkplug_") && line.split(' ').count() == 2, "{line}");
        }
    }

    #[test]
    fn the_runtime_profile_is_a_label_series_even_with_telemetry_off() {
        use crate::profile::{ProfileEvidence, RuntimeProfile};
        let render = |t: &Telemetry| {
            let mut s = String::new();
            t.render_prometheus(&mut s);
            s
        };
        // Telemetry that belongs to no engine has no profile to report.
        let bare = Telemetry::default();
        assert_eq!(bare.runtime_profile(), None);
        assert!(!render(&bare).contains("runtime_profile"));
        let routed = ProfileEvidence { routed_blocks: 28, dense_blocks: 4 };
        let auto = RuntimeProfile::Auto.resolve(routed).unwrap();
        let t = Telemetry::new(TelemetryConfig { enabled: false, ..Default::default() }).with_runtime_profile(auto);
        assert_eq!(t.runtime_profile(), Some(auto));
        let s = render(&t);
        assert!(s.contains("# TYPE sparkplug_runtime_profile gauge\n"), "{s}");
        assert!(s.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"auto\"} 1\n"), "{s}");
        assert!(s.contains("sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"auto\"} 0\n"), "{s}");
        let explicit = RuntimeProfile::Dense.resolve(ProfileEvidence { routed_blocks: 0, dense_blocks: 32 }).unwrap();
        let s = render(&Telemetry::default().with_runtime_profile(explicit));
        assert!(s.contains("sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"dense\"} 1\n"), "{s}");
        assert!(s.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"dense\"} 0\n"), "{s}");
        for line in s.lines().filter(|l| !l.starts_with('#')) {
            assert!(line.starts_with("sparkplug_") && line.split(' ').count() == 2, "{line}");
        }
    }

    /// ADR-015: the tokens a constraint refused are on the page, under the name the dashboard reads.
    #[test]
    fn tokens_drawn_again_are_a_counter_of_the_page() {
        let page = |t: &Telemetry| {
            let mut s = String::new();
            t.render_prometheus(&mut s);
            s
        };
        let series = |n: u64| {
            format!(
                "# HELP sparkplug_constraint_redrawn_total Tokens drawn again because a constraint did not allow the first one.\n\
                 # TYPE sparkplug_constraint_redrawn_total counter\nsparkplug_constraint_redrawn_total {n}\n"
            )
        };
        let t = Telemetry::default();
        assert!(page(&t).contains(&series(0)), "{}", page(&t));
        t.redrawn(3);
        t.redrawn(2);
        assert_eq!(t.redrawn_tokens(), 5);
        assert!(page(&t).contains(&series(5)), "{}", page(&t));
        assert_eq!(page(&t).matches("# TYPE sparkplug_constraint_redrawn_total ").count(), 1);
        let off = Telemetry::new(TelemetryConfig { enabled: false, ..Default::default() });
        off.redrawn(3);
        assert!(page(&off).contains(&series(0)));
    }

    #[test]
    fn a_source_writes_to_every_page_from_then_on() {
        let t = Telemetry::default();
        let page = || {
            let mut s = String::new();
            t.render_prometheus(&mut s);
            s
        };
        let before = page();
        let asked = std::sync::Arc::new(AtomicU64::new(0));
        let count = asked.clone();
        t.add_source(Box::new(move |out| {
            let _ = writeln!(out, "sparkplug_asked {}", count.fetch_add(1, Relaxed) + 1);
        }));
        assert!(!before.contains("sparkplug_asked"));
        assert!(page().ends_with("\nsparkplug_asked 1\n") && page().ends_with("\nsparkplug_asked 2\n"));
        assert!(format!("{t:?}").contains("1 sources"));
    }
}

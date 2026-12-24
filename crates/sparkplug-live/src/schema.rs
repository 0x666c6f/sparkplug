//! The JSON of `/v1/telemetry/*`, version 1: the contract between this crate, the dashboard and the diagnostic bundle.
//!
//! Units are part of the names. `None` is `null` and means "cannot be known here", never zero. A field may be added at any
//! time; renaming or redefining one raises [`SCHEMA`].
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub const SCHEMA: u32 = 1;

/// Everything at once: `/v1/telemetry/snapshot`, and the event `hello`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: u32,
    pub build: Build,
    pub engine: EngineFacts,
    pub weights: Weights,
    pub frame: Frame,
    /// Finished requests, newest first, at most 256.
    pub recent: Vec<Request>,
    /// Open ones first, then the last 64 that ended.
    pub anomalies: Vec<Anomaly>,
    /// Every sample of `/metrics`, keyed as it stands there.
    pub series: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Build {
    pub version: String,
    pub git_sha: String,
    pub started_unix_ms: u64,
}

/// What does not change while the server runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineFacts {
    pub model: String,
    pub arch: String,
    pub recipe: String,
    pub artifact_uuid: String,
    pub backend: String,
    pub residency: String,
    pub runtime_profile: String,
    pub slots: u32,
    pub max_concurrency: u32,
    pub queue_capacity: u32,
    pub max_context: u32,
    pub mtp_k: u32,
    pub kv_bytes_per_token: u64,
    /// Of a conversation as long as the context. With `--kv-pool` no slot has memory of its own, and this is the most that one takes of the pool.
    pub kv_bytes_per_slot: u64,
    pub ring_bytes_per_slot: u64,
    pub checkpoint_bytes: u64,
    /// `None` for a dense model.
    pub moe: Option<MoeFacts>,
    /// What one more row costs a step, as the scheduler reckons it.
    pub draft_row_ms: Option<f64>,
    /// 273e9 on GB10.
    pub peak_bytes_per_s: Option<f64>,
    /// 233e9 on GB10.
    pub sustained_bytes_per_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeFacts {
    pub blocks: Vec<u32>,
    pub experts: u32,
    pub top_k: u32,
    pub expert_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    pub file_bytes: u64,
    pub bytes: u64,
    pub tensors: u32,
    pub parts: Vec<WeightPart>,
    pub integrity: Integrity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightPart {
    pub component: String,
    pub block: Option<u32>,
    pub format: String,
    pub tensors: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Integrity {
    pub matched_at_start: u32,
    pub mismatches: u32,
    /// Checks repeated while the engine is idle.
    pub passes: u64,
    pub last_pass_unix_ms: Option<u64>,
}

/// What changes: one of these up to four times a second.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub seq: u64,
    pub unix_ms: u64,
    pub state: EngineState,
    pub uptime_s: f64,
    pub load: Load,
    pub decode: Decode,
    pub prefill: Prefill,
    pub latency: Latency,
    pub memory: Memory,
    pub bandwidth: Option<Bandwidth>,
    pub gpu: Option<Gpu>,
    pub experts: Option<ExpertLine>,
    /// Waiting and active, at most 64.
    pub requests: Vec<Request>,
    pub anomalies_open: u32,
    pub spans_lost: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineState {
    Starting,
    Ready,
    Busy,
    Draining,
    Stopped,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Load {
    pub active: u32,
    pub queued: u32,
    pub max_concurrency: u32,
    pub slots: u32,
    pub slots_leased: u32,
    pub streams_per_step: Option<f64>,
}

/// Tokens a second, by three measures. `now` covers the last two seconds, `ewma10` forgets with a time constant of ten,
/// `mean60` covers a minute.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Rate {
    pub now: Option<f64>,
    pub ewma10: Option<f64>,
    pub mean60: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decode {
    pub tokens_per_s: Rate,
    pub tokens_total: u64,
    pub tokens_per_step: Option<f64>,
    pub busy_ratio: f64,
    /// Without the drafts that a constraint was certain of.
    pub acceptance: Option<f64>,
    /// The acceptance above which one more draft pays for its row.
    pub pays_above: Option<f64>,
    pub by_source: BTreeMap<String, Drafts>,
}

/// Of the last 60 s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Drafts {
    pub drafted: u64,
    pub accepted: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prefill {
    /// Per second *spent reading prompts*: the speed of reading, not the share of it.
    pub tokens_per_s: Rate,
    pub busy_ratio: f64,
    pub computed_total: u64,
    pub restored_total: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Latency {
    pub itl_us: Option<Dist>,
    pub tpot_us: Option<Dist>,
    /// `all`, `miss`, `repeat`, `continuation`.
    pub ttft_us: BTreeMap<String, Dist>,
    /// The last 60 s.
    pub itl_columns: Option<Columns>,
    /// The last 60 s; a step counts once per stream, as on `/metrics`.
    pub steps: Vec<ShapeDist>,
    /// The long pauses of the last 60 s; `None` where no stream wrote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pauses: Option<PauseSplit>,
    /// The time between two pieces of text of a stream, by the streams that decoded with it: the last 60 s.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_streams: Vec<StreamsDist>,
    /// Whether the engine still writes as it did at first, shape by shape. Empty until a shape ran in two periods.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stability: Vec<Stability>,
}

/// A figure in the first period of ten minutes that has it, and in the latest.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Course {
    pub first: f64,
    pub now: f64,
    /// `now` ÷ `first` − 1.
    pub change: f64,
    /// (Highest − lowest) ÷ median of the periods of the last 24 hours.
    pub spread: f64,
}

/// The steps of one shape over the hours: so many streams, and a window with room for `k` drafts. A period of ten minutes counts
/// if they took ten seconds of it or more. Steps that captured a graph are left out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stability {
    pub streams: u32,
    pub k: u32,
    /// Those of the last 24 hours that count.
    pub periods: u32,
    /// When the first of all and the latest ended.
    pub first_unix_ms: u64,
    pub now_unix_ms: u64,
    /// Tokens of all streams ÷ time in these steps.
    pub tokens_per_s: Course,
    /// The time between two pieces of text of a stream.
    pub pause_p50_us: Course,
    pub pause_p99_us: Course,
}

/// How evenly streams write when so many write at once. A step gives a stream one piece: a token, or several where drafts were
/// accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamsDist {
    pub streams: u32,
    /// The time between two pieces.
    pub us: Dist,
    pub tokens_per_piece: f64,
    /// Tokens of the slowest stream ÷ those of the median one, of so many streams that wrote together for ten seconds: the
    /// lowest of the last minute. `None` where there was no such time.
    pub fairness: Option<f64>,
}

/// What streams lost in their long pauses: gaps between two tokens of 0.1 s or more, of which at least half was not the
/// usual time of the stream's own step.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PauseSplit {
    pub n: u32,
    /// By what the engine did meanwhile: `prompt`, `slot`, `restore_ram`, `restore_ssd`, `graph`, `slow_step`, `other_steps`,
    /// `client`, `unknown`. Two streams that wait for the same thing both count.
    pub lost_ms: BTreeMap<String, f64>,
    /// The time that streams wrote, long pauses included: from token to token, summed over them.
    pub written_ms: f64,
    pub window_s: u32,
}

/// At most 48 columns of equal width; the last one holds everything above.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Columns {
    pub from_us: u32,
    pub width_us: u32,
    pub n: Vec<u32>,
}

/// Exact percentiles by nearest rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Dist {
    pub p50: u32,
    pub p95: u32,
    pub p99: u32,
    pub max: u32,
    pub n: u32,
    pub window_s: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeDist {
    pub streams: u32,
    pub k: u32,
    /// `none`, `mtp`, `lookup`, `prediction`, `forced`.
    pub source: String,
    pub us: Dist,
    pub mean_us: u32,
    pub best_p50_us: Option<u32>,
    pub tokens_per_step: f64,
    pub acceptance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub page_cache_bytes: u64,
    pub dirty_bytes: u64,
    pub swap_free_bytes: u64,
    pub pressure_avg10: Option<f64>,
    pub rows: Vec<MemoryRow>,
    /// One per slot.
    pub slots: Vec<SlotUse>,
    pub unexplained_bytes: Option<i64>,
    pub host_trend_bytes_per_h: Option<f64>,
    /// Discrete GPUs only.
    pub vram: Option<Vram>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRow {
    pub id: String,
    pub place: Place,
    pub reserved_bytes: u64,
    pub used_bytes: Option<u64>,
}

/// Not active, but with bytes: held for the conversation's next turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SlotUse {
    pub request: Option<u64>,
    pub active: bool,
    pub kv_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    Device,
    Host,
    PageCache,
    Ssd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vram {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bandwidth {
    pub step_bytes: u64,
    pub bytes_per_s: f64,
    pub of_peak: Option<f64>,
    pub basis: Basis,
}

/// Whether the distinct experts of a step were counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Counted,
    Estimated,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    pub temperature_c: Option<f64>,
    pub power_w: Option<f64>,
    pub utilization: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub sm_clock_max_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    /// `sw_power_cap`, `hw_slowdown`, `sw_thermal`, `hw_thermal`, `power_brake`; `low_clock` where the GPU gives no reasons.
    pub throttle: Option<Vec<String>>,
    pub other_processes: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpertLine {
    pub distinct_per_step: f64,
    pub effective_min: f64,
    pub effective_median: f64,
    pub silent: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub id: u64,
    pub state: Phase,
    pub slot: Option<u32>,
    pub submitted_unix_ms: u64,
    /// Until now, or until its end.
    pub age_ms: u64,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    /// Position reached in the prompt, the restored part included.
    pub prefilled_tokens: u32,
    pub output_tokens: u32,
    pub max_new_tokens: u32,
    pub k: u32,
    /// `lossless_k0`, `speculative`, `lossy`.
    pub mode: String,
    /// `miss`, `repeat`, `continuation`; `None` while it waits.
    pub cache: Option<String>,
    /// Why it had to read tokens that are or were cached; `None` if it read none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_loss: Option<Loss>,
    /// `stream`, `constrained`, `logprobs`, `ignore_eos`, `stalled`, `repeats`.
    pub flags: Vec<String>,
    pub tokens_per_s: Option<f64>,
    /// Counted as in [`Decode`].
    pub acceptance: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub itl_p95_us: Option<u32>,
    pub kv_bytes: u64,
    pub ring_bytes: u64,
    pub queue_ms: f64,
    pub restore_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// `stop`, `length`, `cancelled`, `rejected`, `failed`.
    pub finish: Option<String>,
    /// Its longest pauses of 0.1 s or more, at most five, the longest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pauses: Vec<StreamPause>,
}

/// What a request lost of what the prefix cache has or had of its prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loss {
    /// The one that cost the most: `no_checkpoint`, `evicted_slot`, `evicted_ram`, `evicted_ssd`, `differs`, `unknown`.
    pub reason: String,
    /// The first position of the prompt that no cached text had.
    pub at: u32,
    /// Tokens that were read for this reason.
    pub tokens: u32,
}

/// A long pause between two tokens, as [`PauseSplit`] counts them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamPause {
    /// When the token before it was there, from the request's arrival on.
    pub at_ms: f64,
    pub ms: f64,
    /// What took the most of it.
    pub cause: String,
    /// All that took part of it. The rest is the usual time of its own step.
    pub lost_ms: BTreeMap<String, f64>,
    /// Prompt rows of others that were read in it.
    pub rows: u32,
    pub streams: u32,
}

/// `/debug/requests/{id}`: at most 512 spans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestDetail {
    pub request: Request,
    pub spans: Vec<SpanRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanRow {
    pub kind: String,
    pub at_ms: f64,
    pub ms: f64,
    pub rows: u32,
    pub tokens: u32,
    pub streams: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Queued,
    Restoring,
    Prefilling,
    Decoding,
    Finalizing,
    Done,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Anomaly {
    pub kind: String,
    pub severity: Severity,
    pub since_unix_ms: u64,
    pub ended_unix_ms: Option<u64>,
    pub request: Option<u64>,
    pub value: Option<f64>,
    pub limit: Option<f64>,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Serious,
    Critical,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Appendix A of the design. The dashboard keeps the same block as its test file.
    #[test]
    fn the_frame_of_the_design_comes_back_as_it_went_in() {
        let text = include_str!("../tests/data/frame.json");
        let frame: Frame = serde_json::from_str(text).unwrap();
        assert_eq!(serde_json::to_value(&frame).unwrap(), serde_json::from_str::<Value>(text).unwrap());
        assert_eq!((frame.state, frame.requests.len(), frame.memory.rows[4].place), (EngineState::Busy, 3, Place::PageCache));
        assert_eq!(frame.prefill.tokens_per_s, Rate { now: None, ewma10: Some(3571.0), mean60: Some(3580.0) });
    }

    /// Who reads it may be older than who wrote it.
    #[test]
    fn a_field_that_is_added_later_does_not_disturb() {
        let mut v: Value = serde_json::from_str(include_str!("../tests/data/frame.json")).unwrap();
        (v["later"], v["decode"]["later"]) = (1.into(), "x".into());
        assert_eq!(serde_json::from_value::<Frame>(v).unwrap().seq, 4711);
    }
}

//! A copy of the schema of `/v1/telemetry/*`, for the mock and the tests of this crate. The original is
//! `crates/sparkplug-live/src/schema.rs`; once both are in one tree, use that one and delete this file.
//!
//! The JSON of /v1/telemetry/*. Units are part of the names. `None` is `null` and means "cannot be known here", never zero.
//! A field may be added at any time; renaming or redefining one raises SCHEMA.
//! Every type derives Debug, Clone, PartialEq, Serialize, Deserialize. Enums are #[serde(rename_all = "snake_case")].
#![allow(dead_code)]
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub const SCHEMA: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: u32,
    pub build: Build,
    pub engine: EngineFacts,
    pub weights: Weights,
    pub frame: Frame,
    pub recent: Vec<Request>,          // finished, newest first, at most 256
    pub anomalies: Vec<Anomaly>,       // open ones first, then the last 64 that ended
    pub series: BTreeMap<String, f64>, // every sample of /metrics, keyed as it stands there
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Build {
    pub version: String,
    pub git_sha: String,
    pub started_unix_ms: u64,
}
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
    pub kv_bytes_per_slot: u64,
    pub ring_bytes_per_slot: u64,
    pub checkpoint_bytes: u64,
    pub moe: Option<MoeFacts>,              // None for a dense model
    pub draft_row_ms: Option<f64>,          // StepCosts::row_ms of the scheduler (8.3)
    pub peak_bytes_per_s: Option<f64>,      // 273e9 on GB10
    pub sustained_bytes_per_s: Option<f64>, // 233e9 on GB10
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Integrity {
    pub matched_at_start: u32,
    pub mismatches: u32,
    pub passes: u64,
    pub last_pass_unix_ms: Option<u64>, // while idle, v2
}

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
    pub requests: Vec<Request>, // waiting and active, at most 64
    pub anomalies_open: u32,
    pub spans_lost: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rate {
    pub now: Option<f64>,
    pub ewma10: Option<f64>,
    pub mean60: Option<f64>,
} // definitions in 8.1
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decode {
    pub tokens_per_s: Rate,
    pub tokens_total: u64,
    pub tokens_per_step: Option<f64>,
    pub busy_ratio: f64,
    pub acceptance: Option<f64>,
    pub pays_above: Option<f64>,
    pub by_source: BTreeMap<String, Drafts>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Drafts {
    pub drafted: u64,
    pub accepted: u64,
} // of the last 60 s
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prefill {
    pub tokens_per_s: Rate,
    pub busy_ratio: f64,
    pub computed_total: u64,
    pub restored_total: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Latency {
    pub itl_us: Option<Dist>,
    pub tpot_us: Option<Dist>,
    pub ttft_us: BTreeMap<String, Dist>, // all, miss, repeat, continuation
    pub itl_columns: Option<Columns>,    // the last 60 s
    pub steps: Vec<ShapeDist>,           // the last 60 s; a step counts once per stream, as on /metrics
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pauses: Option<PauseSplit>, // the long pauses of the last 60 s; None where no stream wrote
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_streams: Vec<StreamsDist>, // the last 60 s
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stability: Vec<Stability>, // empty until a shape ran in two periods of ten minutes
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Course {
    pub first: f64,
    pub now: f64,
    pub change: f64, // now / first - 1
    pub spread: f64, // (highest - lowest) / median of the periods of 24 h
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stability {
    pub streams: u32,
    pub k: u32,
    pub periods: u32,
    pub first_unix_ms: u64,
    pub now_unix_ms: u64,
    pub tokens_per_s: Course,
    pub pause_p50_us: Course, // between two pieces of text of a stream
    pub pause_p99_us: Course,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamsDist {
    pub streams: u32,
    pub us: Dist, // between two pieces of text of a stream
    pub tokens_per_piece: f64,
    pub fairness: Option<f64>, // the slowest stream / the median one
}
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PauseSplit {
    pub n: u32,
    pub lost_ms: BTreeMap<String, f64>, // prompt, slot, restore_ram, restore_ssd, graph, slow_step, other_steps, client, unknown
    pub written_ms: f64,                // from token to token, summed over the streams
    pub window_s: u32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Columns {
    pub from_us: u32,
    pub width_us: u32,
    pub n: Vec<u32>,
} // at most 48; the last one holds everything above
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    pub source: String, // none, mtp, lookup, prediction, forced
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
    pub slots: Vec<SlotUse>, // one per slot
    pub unexplained_bytes: Option<i64>,
    pub host_trend_bytes_per_h: Option<f64>,
    pub vram: Option<Vram>, // discrete GPUs only
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRow {
    pub id: String,
    pub place: Place,
    pub reserved_bytes: u64,
    pub used_bytes: Option<u64>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotUse {
    pub request: Option<u64>,
    pub active: bool,
    pub kv_bytes: u64,
} // not active, but bytes: held for a next turn
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    Device,
    Host,
    PageCache,
    Ssd,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vram {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bandwidth {
    pub step_bytes: u64,
    pub bytes_per_s: f64,
    pub of_peak: Option<f64>,
    pub basis: Basis,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Counted,
    Estimated,
} // whether the distinct experts were counted (7.2)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    pub temperature_c: Option<f64>,
    pub power_w: Option<f64>,
    pub utilization: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub sm_clock_max_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub throttle: Option<Vec<String>>, // sw_power_cap, hw_slowdown, sw_thermal, hw_thermal, power_brake; low_clock (7.5)
    pub other_processes: Option<u32>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    pub age_ms: u64, // age: until now, or until its end
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub prefilled_tokens: u32, // position reached in the prompt, restored part included
    pub output_tokens: u32,
    pub max_new_tokens: u32,
    pub k: u32,
    pub mode: String,          // lossless_k0, speculative, lossy
    pub cache: Option<String>, // miss, repeat, continuation; None while it waits
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_loss: Option<Loss>, // None if it read nothing that is or was cached
    pub flags: Vec<String>,    // stream, constrained, logprobs, ignore_eos, stalled, repeats
    pub tokens_per_s: Option<f64>,
    pub acceptance: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub itl_p95_us: Option<u32>,
    pub kv_bytes: u64,
    pub ring_bytes: u64,
    pub queue_ms: f64,
    pub restore_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: Option<String>, // stop, length, cancelled, rejected, failed
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pauses: Vec<StreamPause>, // of 0.1 s or more, at most five, the longest first
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loss {
    pub reason: String, // no_checkpoint, evicted_slot, evicted_ram, evicted_ssd, differs, unknown
    pub at: u32,        // the first position of the prompt that no cached text had
    pub tokens: u32,    // read for this reason
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamPause {
    pub at_ms: f64, // when the token before it was there, from the request's arrival on
    pub ms: f64,
    pub cause: String,
    pub lost_ms: BTreeMap<String, f64>,
    pub rows: u32, // prompt rows of others that were read in it
    pub streams: u32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestDetail {
    pub request: Request,
    pub spans: Vec<SpanRow>,
} // /debug/requests/{id}; at most 512 spans (9.1)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanRow {
    pub kind: String,
    pub at_ms: f64,
    pub ms: f64,
    pub rows: u32,
    pub tokens: u32,
    pub streams: u32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Serious,
    Critical,
}

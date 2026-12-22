//! Command-line definitions (API_AND_CLI.md §1–§5).
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use sparkplug_core::backend::SPK_FULL_K_ENTRIES;

pub mod guard;

pub const LONG_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (git ",
    env!("SPARKPLUG_GIT_SHA"),
    "; features: ",
    env!("SPARKPLUG_FEATURES"),
    "; abi ",
    env!("SPARKPLUG_ABI_VERSION"),
    ")"
);

#[derive(Debug, Parser)]
#[command(name = "sparkplug", version, long_version = LONG_VERSION, about = "Single-request inference for NemoChonk-Nano on GB10")]
pub struct Cli {
    /// TOML file with the flags that are not typed: `max_context = 65536` under `[serve]` is `serve
    /// --max-context 65536`. A flag wins over its variable, a variable over the file.
    #[arg(long, global = true, env = "SPARKPLUG_CONFIG", value_name = "FILE")]
    pub config: Option<PathBuf>,
    #[arg(long, global = true, env = "SPARKPLUG_LOG_LEVEL", default_value = "info")]
    pub log_level: LogLevel,
    /// Logs go to stderr; stdout is reserved for results.
    #[arg(long, global = true, env = "SPARKPLUG_LOG_FORMAT", default_value = "text")]
    pub log_format: LogFormat,
    #[arg(long, global = true, env = "SPARKPLUG_COLOR", default_value = "auto")]
    pub color: Color,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum LogFormat {
    Text,
    Json,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Color {
    Auto,
    Always,
    Never,
}

/// `--default-reasoning-effort`.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum ReasoningEffortArg {
    None,
    Low,
    High,
    Max,
}

/// `--reasoning-field`.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum ReasoningFieldArg {
    Reasoning,
    #[value(name = "reasoning_content")]
    ReasoningContent,
    Both,
}

/// `--stream-granularity`.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum StreamGranularityArg {
    Step,
    Token,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Serve the OpenAI-compatible HTTP API.
    Serve(ServeArgs),
    /// One answer in the terminal, or with -i a chat.
    Run(RunArgs),
    /// Measure the gates of SPEC.md §10.
    Bench(BenchArgs),
    /// Convert a checkpoint into a .splug artifact, or verify / inspect one.
    Convert(ConvertArgs),
    /// Say what would stop or slow `serve` on this machine, without starting it.
    ///
    /// Takes the flags of `serve`. Loads no weights and needs no GPU; the exit code is the one `serve`
    /// would end with.
    Doctor(DoctorArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Residency {
    Auto,
    /// Trunk, head and MTP in device memory; embedding and experts zero-copy from the page cache.
    Hybrid,
    Registered,
    Pageable,
    Pinned,
    Device,
}

impl Residency {
    pub fn name(self) -> &'static str {
        match self {
            Residency::Auto => "auto",
            Residency::Hybrid => "hybrid",
            Residency::Registered => "registered",
            Residency::Pageable => "pageable",
            Residency::Pinned => "pinned",
            Residency::Device => "device",
        }
    }
}

/// `--mlock` (WEIGHT_FORMAT.md §7.4 step 7).
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Mlock {
    /// Lock the pages a device reads from the page cache when nothing else pins them, if
    /// RLIMIT_MEMLOCK allows; nothing on the device tier or the reference backend.
    Auto,
    /// Lock every artifact page the kernels read from the mapping; fail if the kernel refuses.
    On,
    Off,
}

/// `--precapture`: step programs as CUDA graphs (ARCHITECTURE.md §9.3).
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum PrecaptureArg {
    /// Capture the program of a step shape the first time it runs and replay it afterwards.
    Default,
    /// As `default` (every shape is captured on first use).
    All,
    /// No graphs: every step is launched kernel by kernel.
    None,
}

/// Which backend runs the kernels.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum BackendChoice {
    /// CUDA for NemoChonk-Nano; the reference backend for the tiny fixtures, for dense GQA and for
    /// Qwen4 MoE artifacts (their kernels, K15 to K18, are the reference backend's alone so far).
    Auto,
    /// The CPU FP32 oracle (tiny fixtures only at useful speed).
    Reference,
    Cuda,
    /// Every launch on CUDA and on the reference backend over the same memory, each output held
    /// to its tolerance (CUDA_KERNELS.md §6.1). Slow; needs `--residency registered`.
    Shadow,
}

/// The runtime profile of ADR-011: which execution path the engine runs over the weights.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum ProfileChoice {
    /// Follow the artifact: `moe` if any block holds a router or routed experts, `dense` otherwise.
    Auto,
    /// The sparse routed-expert path.
    Moe,
    /// The dense path: no router and no expert gather. Refused on an artifact with routed experts.
    Dense,
}

impl ProfileChoice {
    pub fn name(self) -> &'static str {
        sparkplug_core::RuntimeProfile::from(self).name()
    }
}

impl From<ProfileChoice> for sparkplug_core::RuntimeProfile {
    fn from(c: ProfileChoice) -> Self {
        match c {
            ProfileChoice::Auto => sparkplug_core::RuntimeProfile::Auto,
            ProfileChoice::Moe => sparkplug_core::RuntimeProfile::Moe,
            ProfileChoice::Dense => sparkplug_core::RuntimeProfile::Dense,
        }
    }
}

/// How a boolean flag reads its variable: `1`/`0` as well as `true`/`false` (API_AND_CLI.md §1.1),
/// `yes`/`no` and `on`/`off`. Every boolean with an `env` needs it: clap's own parser for a plain
/// `bool` knows `true` and `false` alone, and exits 2 on the `1` of an environment file.
fn boolean() -> clap::builder::BoolishValueParser {
    clap::builder::BoolishValueParser::new()
}

/// Engine and model flags shared by `serve`, `run` and `bench`.
#[derive(Debug, Clone, Args)]
pub struct EngineArgs {
    #[arg(long, env = "SPARKPLUG_BACKEND", default_value = "auto")]
    pub backend: BackendChoice,
    /// Runtime profile (ADR-011). Not the kernel profiler: that is `bench --suite kernels`.
    #[arg(long = "profile", env = "SPARKPLUG_PROFILE", default_value = "auto", value_name = "PROFILE")]
    pub runtime_profile: ProfileChoice,
    /// Tokens per slot; 64 ≤ N ≤ 524,288, multiple of 64.
    #[arg(long, env = "SPARKPLUG_MAX_CONTEXT", default_value_t = 131_072, value_parser = clap::value_parser!(u32).range(64..))]
    pub max_context: u32,
    /// Default K (draft tokens per step), the most of them where `--k-policy` is `auto`; 0 is exact
    /// decode without the drafter. Above 2 a slot
    /// keeps a state ring of K + 2 entries, and a step program its 24 rows: K drafts a slot for up
    /// to 24 ÷ (1 + K) of them. The tokens are the same at every K.
    #[arg(long, env = "SPARKPLUG_MTP_K", default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=7))]
    pub mtp_k: u8,
    #[arg(long, env = "SPARKPLUG_RESIDENCY", default_value = "auto")]
    pub residency: Residency,
    /// Lock artifact pages in memory (mlock2 with MLOCK_ONFAULT).
    #[arg(long, env = "SPARKPLUG_MLOCK", default_value = "auto")]
    pub mlock: Mlock,
    /// Prepare the artifact after the device context instead of beside it (to compare start-up times).
    #[arg(long, env = "SPARKPLUG_SERIAL_START", value_parser = boolean(), hide = true)]
    pub serial_start: bool,
    #[arg(long, env = "SPARKPLUG_ROUTER_MIN_K", default_value_t = 6)]
    pub router_min_k: u32,
    #[arg(long, env = "SPARKPLUG_ROUTER_CUM_MASS", default_value_t = 0.90)]
    pub router_cum_mass: f32,
    #[arg(long, env = "SPARKPLUG_ROUTER_UNPRUNED_BLOCKS", value_delimiter = ',', default_value = "27")]
    pub router_unpruned_blocks: Vec<u16>,
    #[arg(long, env = "SPARKPLUG_NO_ROUTER_PRUNING", value_parser = boolean())]
    pub no_router_pruning: bool,
    /// Run the LM head and the draft head in full, without their Q2 screens: the baseline of an A/B
    /// against the screens.
    #[arg(long, env = "SPARKPLUG_NO_HEAD_SCREEN", value_parser = boolean())]
    pub no_head_screen: bool,
    /// Draft from the full draft head instead of its Q2 screen (lever L1); the LM head keeps its own.
    /// The drafts may differ, the emitted tokens do not.
    #[arg(long, env = "SPARKPLUG_NO_DRAFT_SCREEN", value_parser = boolean())]
    pub no_draft_screen: bool,
    /// Run every step on one stream instead of running its routed experts beside the mixer on a
    /// second stream (ADR-013 §3). The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_NO_DUAL_STREAM", value_parser = boolean())]
    pub no_dual_stream: bool,
    /// The most decoding slots one step program advances together; 1 runs a program per slot, one
    /// after the other. The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_STEP_BATCH", default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub step_batch: u32,
    /// With `--k-policy fixed`, and for requests that name their K: the most slots a step program makes
    /// so many drafts for; a larger one makes one draft a slot, which is faster (ADR-003). The tokens are
    /// the same either way.
    #[arg(long, env = "SPARKPLUG_MTP_FULL_BATCH", default_value_t = SPK_FULL_K_ENTRIES, value_parser = clap::value_parser!(u32).range(0..=8))]
    pub mtp_full_batch: u32,
    #[command(flatten)]
    pub drafts: crate::wire::drafter::DraftArgs,
    /// Audit every N-th screened step against the full head (0: never); a step that disagrees is
    /// finished from the full logits and counted as a host step.
    #[arg(long, env = "SPARKPLUG_HEAD_AUDIT", default_value_t = 0)]
    pub head_audit: u32,
    /// Step programs as replayed CUDA graphs, or (`none`) launched kernel by kernel.
    #[arg(long, env = "SPARKPLUG_PRECAPTURE", default_value = "default")]
    pub precapture: PrecaptureArg,
    /// Turn off the default-on telemetry (histograms, span ring, /metrics series of ADR-007).
    #[arg(long, env = "SPARKPLUG_NO_TELEMETRY", value_parser = boolean())]
    pub no_telemetry: bool,
    /// JSONL flight recorder: one JSON object per span and per request (ADR-007).
    #[arg(long, env = "SPARKPLUG_TRACE_OUT", value_name = "FILE.jsonl")]
    pub trace_out: Option<PathBuf>,
    /// Keep what the slots lose in this much RAM, taken at start-up; 0 is off. 1GiB holds 180,000
    /// tokens of KV rows.
    #[arg(long, env = "SPARKPLUG_RAM_TIER", value_name = "SIZE", default_value = "0", value_parser = parse_size)]
    pub ram_tier: u64,
    #[command(flatten)]
    pub ssd_cache: sparkplug_ssd_cache::flags::SsdCacheFlags,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// The artifact to serve. (`doctor` can do without one.)
    #[arg(env = "SPARKPLUG_MODEL", value_name = "ARTIFACT.splug", required = true)]
    pub artifact: Option<PathBuf>,
    #[arg(long, env = "SPARKPLUG_HOST", default_value = "127.0.0.1", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub host: String,
    #[arg(long, env = "SPARKPLUG_PORT", default_value_t = 8000)]
    pub port: u16,
    /// Names accepted in `model` and listed by /v1/models.
    #[arg(long, env = "SPARKPLUG_SERVED_MODEL_NAME", num_args = 1.., default_value = "nemochonk-nano")]
    pub served_model_name: Vec<String>,
    #[arg(long, env = "SPARKPLUG_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Requests decoding at once (multi-slot continuous batching); 1 is the strict FIFO.
    #[arg(long, env = "SPARKPLUG_MAX_CONCURRENCY", default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub max_concurrency: u32,
    /// State slots; default = --max-concurrency.
    #[arg(long, env = "SPARKPLUG_SLOTS")]
    pub slots: Option<u32>,
    #[arg(long, env = "SPARKPLUG_CHECKPOINT_BUDGET", default_value = "4GiB", value_parser = parse_size)]
    pub checkpoint_budget: u64,
    #[arg(long, env = "SPARKPLUG_TURN_KEEP", default_value_t = 8)]
    pub turn_keep: u32,
    /// Tokens between anchor checkpoints; a multiple of 64; 0 disables anchors.
    #[arg(long, env = "SPARKPLUG_ANCHOR_INTERVAL", default_value_t = 4096, value_parser = parse_anchor_interval)]
    pub anchor_interval: u32,
    /// Reuse a slot in place if the shared prefix is at least this fraction of it.
    #[arg(long, env = "SPARKPLUG_FORK_THRESHOLD", default_value_t = 0.5, value_parser = parse_fraction)]
    pub fork_threshold: f32,
    /// Requests that may wait while --max-concurrency others are active; the next one gets 429.
    #[arg(long, env = "SPARKPLUG_QUEUE_CAPACITY", default_value_t = 8, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=u32::MAX as u64))]
    pub queue_capacity: usize,
    /// Rows per prefill pass.
    #[arg(long, env = "SPARKPLUG_MAX_PREFILL_ROWS", default_value_t = 8192, value_parser = clap::value_parser!(u32).range(1..=8192))]
    pub max_prefill_rows: u32,
    /// Rows of prompt read between two tokens of the streams that decode: fewer keep them smoother,
    /// more read a prompt sooner.
    #[arg(long, env = "SPARKPLUG_INTERLEAVED_PREFILL_ROWS", default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=8192))]
    pub interleaved_prefill_rows: u32,
    #[arg(long, env = "SPARKPLUG_MAX_BODY_BYTES", default_value = "32MiB", value_parser = parse_size)]
    pub max_body_bytes: u64,
    /// Seconds a client may take nothing of what is there for it, or be out of reach, before its
    /// request is cancelled; 0 waits for ever.
    #[arg(long, env = "SPARKPLUG_CLIENT_TIMEOUT", default_value_t = 30, value_name = "SECS")]
    pub client_timeout: u64,
    /// Seconds the active requests get to finish after the first SIGINT or SIGTERM.
    #[arg(long, env = "SPARKPLUG_SHUTDOWN_GRACE", default_value_t = 30, value_parser = clap::value_parser!(u64).range(..=u32::MAX as u64))]
    pub shutdown_grace: u64,
    /// Verify every payload checksum at start (slow; breaks the cold-start gate by design).
    #[arg(long, env = "SPARKPLUG_VERIFY_PAYLOAD", value_parser = boolean())]
    pub verify_payload: bool,
    /// Run one decode step before reporting ready (the warm-up step of the cold-start budget).
    #[arg(long, env = "SPARKPLUG_WARMUP", value_parser = boolean())]
    pub warmup: bool,
    /// Leave Nagle's algorithm on for accepted sockets (TCP_NODELAY is on by default).
    #[arg(long, env = "SPARKPLUG_NO_TCP_NODELAY", value_parser = boolean())]
    pub no_tcp_nodelay: bool,
    /// Applied when a request omits `temperature` (model card: 1.0).
    #[arg(long, env = "SPARKPLUG_DEFAULT_TEMPERATURE", default_value_t = 1.0)]
    pub default_temperature: f32,
    #[arg(long, env = "SPARKPLUG_DEFAULT_TOP_P", default_value_t = 1.0)]
    pub default_top_p: f32,
    #[arg(long, env = "SPARKPLUG_DEFAULT_MIN_P", default_value_t = 0.005)]
    pub default_min_p: f32,
    /// Rendered into the model settings of a request that sets no `reasoning_effort`.
    #[arg(long, env = "SPARKPLUG_DEFAULT_REASONING_EFFORT", default_value = "high")]
    pub default_reasoning_effort: ReasoningEffortArg,
    /// The response field of reasoning text.
    #[arg(long, env = "SPARKPLUG_REASONING_FIELD", default_value = "reasoning")]
    pub reasoning_field: ReasoningFieldArg,
    /// One SSE chunk per step, or one per token.
    #[arg(long, env = "SPARKPLUG_STREAM_GRANULARITY", default_value = "step")]
    pub stream_granularity: StreamGranularityArg,
    /// Reject unknown request fields instead of ignoring them.
    #[arg(long, env = "SPARKPLUG_STRICT_REQUESTS", value_parser = boolean())]
    pub strict_requests: bool,
    /// Send a trace of each request to the OpenTelemetry collector at HOST[:PORT] or an http:// URL
    /// (OTLP over HTTP with JSON, port 4318). A collector that is slow or gone does not slow serving.
    #[arg(long, env = "SPARKPLUG_OTLP_ENDPOINT", value_name = "ADDR", conflicts_with = "no_telemetry")]
    pub otlp_endpoint: Option<sparkplug_otlp::Endpoint>,
    #[command(flatten)]
    pub guard: guard::GuardArgs,
    #[command(flatten)]
    pub engine: EngineArgs,
}

/// The command line of `serve`, looked at instead of run.
#[derive(Debug, Args)]
#[command(mut_arg("artifact", |a| a.required(false).help("The artifact to check; without one, the machine alone is looked at")))]
pub struct DoctorArgs {
    /// Print one JSON object instead of text.
    #[arg(long)]
    pub json: bool,
    #[command(flatten)]
    pub serve: ServeArgs,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    #[arg(env = "SPARKPLUG_MODEL", value_name = "ARTIFACT.splug")]
    pub artifact: PathBuf,
    /// The user message (stdin if neither this nor --prompt-file is given).
    #[arg(short, long, conflicts_with = "prompt_file")]
    pub prompt: Option<String>,
    #[arg(long, value_name = "FILE")]
    pub prompt_file: Option<PathBuf>,
    /// A chat: every line of stdin is a message, after that of -p or --prompt-file if there is one.
    /// /help lists the commands.
    #[arg(short, long, conflicts_with_all = ["raw", "json"])]
    pub interactive: bool,
    #[arg(long)]
    pub system: Option<String>,
    /// No chat template: `<s>` followed by the tokenised text.
    #[arg(long)]
    pub raw: bool,
    /// The most tokens of an answer [default: 512, and what the context leaves with -i].
    #[arg(long, value_name = "N")]
    pub max_tokens: Option<u32>,
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,
    #[arg(long, default_value_t = 0)]
    pub top_k: u32,
    #[arg(long, default_value_t = 0.005)]
    pub min_p: f32,
    /// Random if absent.
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long, default_value = "high")]
    pub reasoning_effort: ReasoningEffort,
    /// Print one JSON object instead of streaming text.
    #[arg(long)]
    pub json: bool,
    /// TTFT, decode tok/s and cached tokens to stderr.
    #[arg(long)]
    pub stats: bool,
    #[command(flatten)]
    pub engine: EngineArgs,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn name(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
        }
    }
}

#[derive(Debug, Args)]
pub struct BenchArgs {
    #[arg(value_name = "ARTIFACT.splug", required_unless_present = "url")]
    pub artifact: Option<PathBuf>,
    #[arg(long)]
    pub suite: Suite,
    /// Measure an OpenAI-compatible server over HTTP instead (suites decode, prefill, soak).
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,
    /// The `model` sent to --url (default: the first the server lists).
    #[arg(long, value_name = "NAME")]
    pub model: Option<String>,
    /// Bearer token for --url.
    #[arg(long, env = "SPARKPLUG_API_KEY", hide_env_values = true, value_name = "KEY")]
    pub api_key: Option<String>,
    /// Exit 8 if a gate of the selected suites fails or is not established; exit 4 when the
    /// backend cannot be judged (the reference backend).
    #[arg(long)]
    pub gate: bool,
    /// Machine-readable results.
    #[arg(long, value_name = "FILE.json")]
    pub report: Option<PathBuf>,
    /// The same results as Markdown.
    #[arg(long, value_name = "FILE.md")]
    pub report_md: Option<PathBuf>,
    /// Print deltas against a saved report.
    #[arg(long, value_name = "FILE.json")]
    pub compare: Option<PathBuf>,
    /// The benchmark prompt inline (default: a fixed bench text).
    #[arg(long, conflicts_with = "prompt_file")]
    pub prompt: Option<String>,
    /// The benchmark prompt from a file.
    #[arg(long, value_name = "FILE")]
    pub prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 256)]
    pub max_tokens: u32,
    /// Warm passes after the cold one; timed starts of cold-start; runs per prefill probe.
    #[arg(long, visible_alias = "passes", default_value_t = 5)]
    pub warm_passes: u32,
    /// One seed per warm pass.
    #[arg(long, value_delimiter = ',', default_value = "42,43,44,45,46", value_name = "LIST")]
    pub seeds: Vec<u64>,
    /// Sampling temperature of the decode suite; `--suite all` also runs it at 0.6.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
    /// Runs the decode suite once for each K of the list: 0, 1, 2, or auto for the engine's choice
    /// (default: once, at --mtp-k or at the server's own).
    #[arg(long, value_delimiter = ',', env = "SPARKPLUG_BENCH_K", value_name = "LIST")]
    pub k: Vec<crate::bench::k::K>,
    /// Cold prefill probe lengths, in tokens.
    #[arg(long, value_delimiter = ',', default_value = "5960,8139", value_name = "LIST")]
    pub prefill_tokens: Vec<u32>,
    /// Soak length in seconds.
    #[arg(long, default_value_t = 1800, value_name = "SECS")]
    pub duration: u64,
    /// Reference logits for model parity.
    #[arg(long, value_name = "DIR")]
    pub ref_dir: Option<PathBuf>,
    /// Requests decoded at once in the soak and in the servers cold-start spawns; with --url, the
    /// number of client streams of the soak.
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub max_concurrency: u32,
    /// Checkpoint budget of the soak engine and of the servers cold-start spawns.
    #[arg(long, default_value = "4GiB", value_parser = parse_size)]
    pub checkpoint_budget: u64,
    /// cold-start: skip the start after posix_fadvise(DONTNEED) (it evicts the artifact for everyone).
    #[arg(long)]
    pub no_cold_disk: bool,
    /// cold-start: one more argument for the spawned `serve`; repeatable (--serve-arg=--warmup).
    #[arg(long = "serve-arg", value_name = "ARG", allow_hyphen_values = true)]
    pub serve_args: Vec<String>,
    #[command(flatten)]
    pub engine: EngineArgs,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Suite {
    Decode,
    Prefill,
    ColdStart,
    Kernels,
    Parity,
    /// Load time and streaming bandwidth of every residency tier (gate G-C0).
    Residency,
    Soak,
    /// K = 2 against K = 0, token for token, at temperature 0 with the full head (gate G-X1).
    Exactness,
    All,
}

#[derive(Debug, Args)]
pub struct ConvertArgs {
    /// Checkpoint directory: params.json, tekken.json, consolidated-*.safetensors — or, for a
    /// dense GQA model in Hugging Face's layout, config.json, tekken.json, model-*.safetensors.
    #[arg(long, value_name = "DIR")]
    pub from_safetensors: Option<PathBuf>,
    /// CHW25V01 routed-expert file (required for recipe w25-int4-mxfp8).
    #[arg(long, value_name = "FILE")]
    pub w25: Option<PathBuf>,
    /// Draft-head shortlist; without it the artifact supports only K = 0.
    #[arg(long, value_name = "FILE.json")]
    pub shortlist: Option<PathBuf>,
    /// Plan-only stand-in for --shortlist in a dry run (default 44,800 for NemoChonk-Nano).
    #[arg(long, value_name = "N", requires = "dry_run")]
    pub shortlist_rows: Option<u64>,
    /// w25-int4-mxfp8 or mxfp4 (the hybrid), int4 (a dense GQA model), fp8 or int4-fp8 (Qwen4 MoE);
    /// `auto` picks from the checkpoint: int4 without routed experts, fp8 for Qwen4 MoE,
    /// w25-int4-mxfp8 for the hybrid.
    #[arg(long, default_value = "auto")]
    pub recipe: String,
    #[arg(short, long, value_name = "FILE.splug")]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub threads: Option<usize>,
    /// Print the layout plan and byte budget; write nothing.
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long)]
    pub reproducible: bool,
    /// Skip the verification pass. Refused with --force when the output exists: an artifact is
    /// replaced only by one that has verified.
    #[arg(long)]
    pub no_verify: bool,
    #[arg(long)]
    pub no_q2_screen: bool,
    /// Replace the output if it exists, once the new artifact has verified.
    #[arg(long)]
    pub force: bool,
    /// Verify an existing artifact; exit 0 or 8.
    #[arg(long, value_name = "FILE.splug", conflicts_with_all = ["inspect", "dry_run"])]
    pub verify: Option<PathBuf>,
    /// Print header, sections, tensors and provenance.
    #[arg(long, value_name = "FILE.splug", conflicts_with = "dry_run")]
    pub inspect: Option<PathBuf>,
    /// JSON output for --inspect, --dry-run and --eagle3.
    #[arg(long)]
    pub json: bool,
    /// Graft an EAGLE-3 drafter (SafeTensors under the Hugging Face names, 3-tap or plain) onto
    /// --base: the output keeps every byte of the base but its MTP block (ADR-013 §2.6).
    #[arg(
        long,
        value_name = "FILE.safetensors",
        requires = "base",
        conflicts_with_all = ["from_safetensors", "w25", "shortlist", "shortlist_rows", "recipe", "no_q2_screen", "verify", "inspect"]
    )]
    pub eagle3: Option<PathBuf>,
    /// The artifact --eagle3 is grafted onto.
    #[arg(long, value_name = "FILE.splug", requires = "eagle3")]
    pub base: Option<PathBuf>,
    /// How a 3-tap drafter's mtp_fc_3tap is stored: int4 (as spark.cu v7 loads it), mxfp8 or bf16 [default: int4].
    #[arg(long, value_name = "FORMAT", requires = "eagle3", value_parser = crate::convert::parse_fc)]
    pub eagle3_fc: Option<sparkplug_eagle3::FcFormat>,
    /// The trunk layers a 3-tap drafter reads [default on NemoChonk-Nano: 2,20,39].
    #[arg(long, value_name = "L0,L1,LAST", requires = "eagle3", value_parser = crate::convert::parse_taps)]
    pub eagle3_taps: Option<[u16; 3]>,
    /// Advise the kernel to drop the base's cached pages once copied (not while a server maps it).
    #[arg(long, requires = "eagle3")]
    pub drop_base_cache: bool,
}

/// A byte count with an optional `KiB`, `MiB` or `GiB` suffix.
/// `--anchor-interval`: a multiple of 64 (0 disables anchors).
fn parse_anchor_interval(s: &str) -> Result<u32, String> {
    let n: u32 = s.parse().map_err(|e| format!("{e}"))?;
    if n % 64 != 0 {
        return Err(format!("{n} is not a multiple of 64"));
    }
    Ok(n)
}

/// `--fork-threshold`: a fraction in [0, 1].
fn parse_fraction(s: &str) -> Result<f32, String> {
    let f: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if !(0.0..=1.0).contains(&f) {
        return Err(format!("{f} is not in [0, 1]"));
    }
    Ok(f)
}

pub fn parse_size(s: &str) -> Result<u64, String> {
    let s = s.trim();
    let (num, mul) =
        [("GiB", 1u64 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)].iter().find_map(|(suf, m)| s.strip_suffix(suf).map(|n| (n.trim(), *m))).unwrap_or((s, 1));
    let n: u64 = num.parse().map_err(|_| format!("{s:?} is not a size (bytes, or KiB / MiB / GiB)"))?;
    n.checked_mul(mul).ok_or_else(|| format!("{s:?} overflows"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_accept_binary_suffixes() {
        assert_eq!(parse_size("4GiB"), Ok(4_294_967_296));
        assert_eq!(parse_size("32MiB"), Ok(33_554_432));
        assert_eq!(parse_size("7 KiB"), Ok(7_168));
        assert_eq!(parse_size("1234"), Ok(1234));
        assert!(parse_size("4GB").is_err());
    }

    #[test]
    fn clap_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    /// The flags of every subcommand, and the global ones, with the variable each reads.
    fn flags_with_variables() -> Vec<(String, clap::Arg)> {
        use clap::CommandFactory;
        let cli = Cli::command();
        let args = cli.get_arguments().chain(cli.get_subcommands().flat_map(|c| c.get_arguments()));
        args.filter_map(|a| Some((a.get_env()?.to_str().unwrap().to_string(), a.clone()))).collect()
    }

    /// Booleans take `1`/`0` and `true`/`false` from their variable (API_AND_CLI.md §1.1): units and
    /// environment files write `1`, which clap's parser for a plain `bool` refuses. The list is
    /// clap's own, so a flag added without the parser fails here.
    #[test]
    fn every_boolean_variable_takes_1_0_true_and_false() {
        use clap::{Arg, ArgAction};
        let mut booleans = std::collections::BTreeSet::new();
        for (name, flag) in flags_with_variables().into_iter().filter(|(_, a)| matches!(a.get_action(), ArgAction::SetTrue | ArgAction::SetFalse)) {
            // The flag's own parser behind an option that takes a value, which is how clap reads a variable.
            let option = Arg::new("v").long("v").action(ArgAction::Set).value_parser(flag.get_value_parser().clone());
            let read = |text: &str| clap::Command::new("probe").arg(option.clone()).try_get_matches_from(["probe", "--v", text]);
            for (text, want) in [("1", true), ("0", false), ("true", true), ("false", false)] {
                let got = read(text).unwrap_or_else(|e| panic!("{name}={text}: {e}"));
                assert_eq!(got.get_one::<bool>("v"), Some(&want), "{name}={text}");
            }
            assert!(read("maybe").is_err(), "{name}: a value that is neither is an error, not a guess");
            booleans.insert(name);
        }
        for name in ["SPARKPLUG_WARMUP", "SPARKPLUG_STRICT_REQUESTS", "SPARKPLUG_NO_TELEMETRY", "SPARKPLUG_NO_DUAL_STREAM"] {
            assert!(booleans.contains(name), "{name} is not among {booleans:?}");
        }
    }

    /// Every long flag of `serve` has its variable, `--some-flag` as `SPARKPLUG_SOME_FLAG`: the unit,
    /// its environment example and API_AND_CLI.md §1.1 all promise it.
    #[test]
    fn every_flag_of_serve_reads_the_variable_named_after_it() {
        use clap::CommandFactory;
        let cli = Cli::command();
        let serve = cli.find_subcommand("serve").unwrap();
        for flag in serve.get_arguments().chain(cli.get_arguments()) {
            let Some(long) = flag.get_long() else { continue };
            let want = format!("SPARKPLUG_{}", long.replace('-', "_").to_uppercase());
            assert_eq!(flag.get_env().and_then(|e| e.to_str()), Some(want.as_str()), "--{long}");
        }
    }

    fn engine_args(argv: &[&str]) -> EngineArgs {
        use clap::Parser;
        match Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}")).command {
            Command::Serve(a) => a.engine,
            Command::Run(a) => a.engine,
            Command::Bench(a) => a.engine,
            Command::Convert(_) => panic!("convert has no engine flags"),
            Command::Doctor(a) => a.serve.engine,
        }
    }

    #[test]
    fn profile_is_an_engine_flag_of_run_serve_and_bench() {
        use sparkplug_core::RuntimeProfile;
        let commands: [&[&str]; 3] =
            [&["sparkplug", "run", "m.splug", "-p", "x"], &["sparkplug", "serve", "m.splug"], &["sparkplug", "bench", "m.splug", "--suite", "decode"]];
        for base in commands {
            assert_eq!(engine_args(base).runtime_profile, ProfileChoice::Auto, "{base:?}: auto is the default");
            for (value, want) in [("auto", RuntimeProfile::Auto), ("moe", RuntimeProfile::Moe), ("dense", RuntimeProfile::Dense)] {
                let argv: Vec<&str> = base.iter().copied().chain(["--profile", value]).collect();
                let got = engine_args(&argv).runtime_profile;
                assert_eq!((RuntimeProfile::from(got), got.name()), (want, value), "{argv:?}");
            }
        }
    }

    #[test]
    fn profile_values_are_closed_and_the_flag_is_not_a_prefix_match() {
        use clap::Parser;
        let bad = Cli::try_parse_from(["sparkplug", "run", "m.splug", "-p", "x", "--profile", "sparse"]).unwrap_err();
        assert_eq!(bad.kind(), clap::error::ErrorKind::InvalidValue);
        assert_eq!(bad.exit_code(), 2);
        // `--profile` is the runtime profile only: no other flag is reached through it by abbreviation
        // (the kernel profiler keeps its own spelling, `--profile-kernels`), and convert has no profile.
        let unknown = Cli::try_parse_from(["sparkplug", "run", "m.splug", "-p", "x", "--prof", "moe"]).unwrap_err();
        assert_eq!(unknown.kind(), clap::error::ErrorKind::UnknownArgument);
        assert!(Cli::try_parse_from(["sparkplug", "convert", "--inspect", "m.splug", "--profile", "moe"]).is_err());
    }
}

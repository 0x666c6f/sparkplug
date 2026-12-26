//! `sparkplug serve`.
use std::path::PathBuf;

use clap::{Args, ValueEnum};

use super::{boolean, parse_fraction, parse_size, EngineArgs};

pub mod guard;

/// `--default-reasoning-effort`.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum ReasoningEffortArg {
    None,
    Low,
    High,
    Max,
}

/// `--effort-none`.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum EffortNoneArg {
    Ask,
    Hold,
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
    #[arg(long, env = "SPARKPLUG_SLOTS", value_parser = clap::value_parser!(u32).range(1..))]
    pub slots: Option<u32>,
    /// Give the slots one pool of KV memory for this many tokens, all conversations together, in place
    /// of memory for --max-context tokens each; 0 is off. What prompts have in common is held once,
    /// and a conversation stays when its slot goes to another one. A request waits while the pool has
    /// no room for its prompt, and an answer that finds the pool full ends with `length`. The tokens
    /// are the same either way. Not with --on-demand-kv, nor with --ssd-cache.
    #[arg(long, env = "SPARKPLUG_KV_POOL", default_value_t = 0, value_name = "POSITIONS", value_parser = parse_kv_pool)]
    pub kv_pool: u64,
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
    /// The longest a request can have its cached state kept in preference to that of others after it has
    /// ended, in seconds (`prompt_cache_retention`, `x_cache_ttl_s`); 0 ignores what requests say about it.
    #[arg(long, env = "SPARKPLUG_CACHE_RETENTION_MAX", default_value_t = 3600, value_name = "SECS", value_parser = clap::value_parser!(u64).range(..=u32::MAX as u64))]
    pub cache_retention_max: u64,
    /// A sub-agent of `/v1/messages` that begins with a whole conversation kept by a cache hint takes another idle slot.
    #[arg(long, env = "SPARKPLUG_FORK_SUB_AGENTS", value_parser = boolean())]
    pub fork_sub_agents: bool,
    /// Requests that may wait while --max-concurrency others are active; the next one gets 429.
    #[arg(long, env = "SPARKPLUG_QUEUE_CAPACITY", default_value_t = 8, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=u32::MAX as u64))]
    pub queue_capacity: usize,
    /// With --kv-pool, grow a shared KV slot only when the stream can accept its next step.
    #[arg(long, env = "SPARKPLUG_KV_GROW_READY_ONLY", value_parser = boolean())]
    pub kv_grow_ready_only: bool,
    /// Rows per prefill pass.
    #[arg(long, env = "SPARKPLUG_MAX_PREFILL_ROWS", default_value_t = 8192, value_parser = clap::value_parser!(u32).range(1..=8192))]
    pub max_prefill_rows: u32,
    /// Rows of prompt read between two tokens of the streams that decode: fewer keep them smoother,
    /// more read a prompt sooner.
    #[arg(long, env = "SPARKPLUG_INTERLEAVED_PREFILL_ROWS", default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=8192))]
    pub interleaved_prefill_rows: u32,
    /// Rows of a pass over prompts that is cut between the layers while streams decode; 0: off. They have a
    /// step after each part, and as many parts as there would be passes of --interleaved-prefill-rows.
    #[arg(long, env = "SPARKPLUG_LAYERED_PREFILL_ROWS", default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=8192))]
    pub layered_prefill_rows: u32,
    #[arg(long, env = "SPARKPLUG_MAX_BODY_BYTES", default_value = "32MiB", value_parser = parse_size)]
    pub max_body_bytes: u64,
    /// Let a spare CPU thread tokenize part of a large text chat in parallel.
    #[arg(long, env = "SPARKPLUG_PARALLEL_ENCODE", value_parser = boolean())]
    pub parallel_encode: bool,
    /// Seconds a client may take nothing of what is there for it, or be out of reach, before its
    /// request is cancelled; 0 waits for ever.
    #[arg(long, env = "SPARKPLUG_CLIENT_TIMEOUT", default_value_t = 30, value_name = "SECS", value_parser = clap::value_parser!(u64).range(..=u32::MAX as u64))]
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
    /// Announce Chat choices in index order for clients that assemble snapshots by index.
    #[arg(long, env = "SPARKPLUG_ORDERED_CHOICE_ROLES", value_parser = boolean())]
    pub ordered_choice_roles: bool,
    /// Leave Nagle's algorithm on for accepted sockets (TCP_NODELAY is on by default).
    #[arg(long, env = "SPARKPLUG_NO_TCP_NODELAY", value_parser = boolean())]
    pub no_tcp_nodelay: bool,
    /// On the OpenAI endpoints for NemoChonk, map minimal to low, medium to high and xhigh to max.
    #[arg(long, env = "SPARKPLUG_OPENAI_EFFORT_ALIASES", value_parser = boolean())]
    pub openai_effort_aliases: bool,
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
    /// What the effort `none` does: `ask` leaves the effort out of the prompt, and the model may reason all the
    /// same; `hold` makes that impossible. The Messages API asks for `none` wherever `thinking` is not turned on.
    #[arg(long, env = "SPARKPLUG_EFFORT_NONE", default_value = "ask")]
    pub effort_none: EffortNoneArg,
    /// The response field of reasoning text.
    #[arg(long, env = "SPARKPLUG_REASONING_FIELD", default_value = "reasoning")]
    pub reasoning_field: ReasoningFieldArg,
    /// One SSE chunk per step, or one per token.
    #[arg(long, env = "SPARKPLUG_STREAM_GRANULARITY", default_value = "step")]
    pub stream_granularity: StreamGranularityArg,
    /// Allow system and developer updates after complete replies and tool results in Mistral chats.
    #[arg(long, env = "SPARKPLUG_INSTRUCTION_UPDATES", value_parser = boolean())]
    pub instruction_updates: bool,
    /// Reject unknown request fields instead of ignoring them.
    #[arg(long, env = "SPARKPLUG_STRICT_REQUESTS", value_parser = boolean())]
    pub strict_requests: bool,
    /// Reuse validated JSON and strict tool grammars in host memory. Enable only for trusted traffic.
    #[arg(long, env = "SPARKPLUG_CACHE_GRAMMARS", value_parser = boolean())]
    pub cache_grammars: bool,
    /// Send a trace of each request to the OpenTelemetry collector at HOST[:PORT] or an http:// URL
    /// (OTLP over HTTP with JSON, port 4318). A collector that is slow or gone does not slow serving.
    #[arg(long, env = "SPARKPLUG_OTLP_ENDPOINT", value_name = "ADDR", conflicts_with = "no_telemetry")]
    pub otlp_endpoint: Option<sparkplug_otlp::Endpoint>,
    /// Serve a live page at /dashboard with the speed of the server, its pauses and their causes, its requests and
    /// its memory. It answers only to this machine; with --api-key its numbers need the key.
    #[arg(long, env = "SPARKPLUG_DASHBOARD", value_parser = boolean())]
    pub dashboard: bool,
    /// Let other machines see the page of --dashboard, as far as --host lets them reach the server. The page then
    /// goes over the network as it is, without encryption; use it with --api-key.
    #[arg(long, env = "SPARKPLUG_DASHBOARD_ALLOW_OTHER_MACHINES", value_parser = boolean())]
    pub dashboard_allow_other_machines: bool,
    #[command(flatten)]
    pub guard: guard::GuardArgs,
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Not a flag. What all of them were given, for `/debug/config`: [`crate::config`] writes it.
    #[arg(skip)]
    pub flags: serde_json::Map<String, serde_json::Value>,
}

/// `--kv-pool`: 0, or as many positions as a pool of pages can have.
fn parse_kv_pool(s: &str) -> Result<u64, String> {
    let n: u64 = s.parse().map_err(|e| format!("{e}"))?;
    match n {
        0 | 256..=0x8000_0000 => Ok(n),
        _ => Err("it is a number of tokens from 256 to 2147483648, or 0 for no pool".into()),
    }
}

/// `--anchor-interval`: a multiple of 64 (0 disables anchors).
fn parse_anchor_interval(s: &str) -> Result<u32, String> {
    let n: u32 = s.parse().map_err(|e| format!("{e}"))?;
    if n % 64 != 0 {
        return Err(format!("{n} is not a multiple of 64"));
    }
    Ok(n)
}

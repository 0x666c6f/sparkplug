//! The flags of the engine and the model, which `serve`, `run` and `bench` share.
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use sparkplug_core::arch::PrefillFp8;
use sparkplug_core::backend::SPK_FULL_K_ENTRIES;
use sparkplug_core::cpu_affinity::CpuAffinity;
use sparkplug_core::engine::{DEFAULT_STEP_BATCH, MAX_STEP_BATCH};

use super::{boolean, parse_share, parse_size};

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
    /// to its tolerance (CUDA_KERNELS.md §6.1). Slow; the residency is `registered`, whether that is said or `auto`.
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

/// Engine and model flags shared by `serve`, `run` and `bench`.
#[derive(Debug, Clone, Args)]
pub struct EngineArgs {
    #[arg(long, env = "SPARKPLUG_BACKEND", default_value = "auto")]
    pub backend: BackendChoice,
    /// Runtime profile (ADR-011). Not the kernel profiler: that is `bench --suite kernels`.
    #[arg(long = "profile", env = "SPARKPLUG_PROFILE", default_value = "auto", value_name = "PROFILE")]
    pub runtime_profile: ProfileChoice,
    /// Tokens per slot, N ≥ 64, rounded down to a multiple of 64. Limited by the model and by
    /// KV storage. Up to 524,288 with private slots or 1,048,576 with enough pages in --kv-pool.
    #[arg(long, env = "SPARKPLUG_MAX_CONTEXT", default_value_t = 131_072, value_parser = clap::value_parser!(u32).range(64..))]
    pub max_context: u32,
    /// Default K (draft tokens per step), the most of them where `--k-policy` is `auto`; 0 is exact
    /// decode without the drafter. Above 2 a slot keeps a state ring of K + 2 entries, and a step
    /// program has room for 32 rows across all slots. With greedy drafting the tokens are the same at every K.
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
    /// The CPUs the threads run on. `off` leaves that to the system. `auto` takes the fast ones where Linux
    /// says which those are: the best cluster of them for the engine thread, the others for everything
    /// else. A list such as `5-9,15-19` is for all threads alike. What cannot be had here is left out, and
    /// the log says what came of it. The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_CPU_AFFINITY", default_value = "off", value_name = "off|auto|LIST")]
    pub cpu_affinity: CpuAffinity,
    /// The routes that a row keeps at least, whatever they weigh.
    #[arg(long, env = "SPARKPLUG_ROUTER_MIN_K", default_value_t = 6, value_parser = clap::value_parser!(u32).range(1..))]
    pub router_min_k: u32,
    /// A row keeps its heaviest routes until they hold this share of its weight; 1 keeps all.
    #[arg(long, env = "SPARKPLUG_ROUTER_CUM_MASS", default_value_t = 0.90, value_parser = parse_share)]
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
    /// Greedy drafting keeps the same output tokens. This flag disables residual sampling.
    #[arg(long, env = "SPARKPLUG_NO_DRAFT_SCREEN", value_parser = boolean())]
    pub no_draft_screen: bool,
    /// Pack the scales of MXFP4 experts in device memory at start-up (MXFP4-S2, ADR-013 §4), so that
    /// a step reads 4% fewer bytes of them: the trunk's in recipe `mxfp4`, the drafter's in every
    /// one. The tokens are the same either way. Without effect unless the weights are in device memory.
    #[arg(long, env = "SPARKPLUG_PACKED_SCALES", value_parser = boolean())]
    pub packed_scales: bool,
    /// Leave W2 of the trunk's MXFP4 experts by row, as the artifact has it. Without the flag it is reordered by
    /// column in device memory at start-up, and a step reads only the columns that W1's output does not
    /// multiply by zero. The tokens are the same either way. Without effect in recipe `w25`, and unless the
    /// weights are in device memory.
    #[arg(long, env = "SPARKPLUG_NO_W2_COLUMNS", value_parser = boolean())]
    pub no_w2_columns: bool,
    /// Not a flag. The LM head in full and the draft head left on its screen: the heads of gate G-X1,
    /// which `bench --suite exactness` asks for. `--no-head-screen` would turn both screens off.
    #[arg(skip)]
    pub full_lm_head: bool,
    /// Run every step on one stream instead of running its routed experts beside the mixer on a
    /// second stream (ADR-013 §3). The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_NO_DUAL_STREAM", value_parser = boolean())]
    pub no_dual_stream: bool,
    /// Let the drafter's passes after the first reuse its attention's selection instead of running
    /// their own indexer. The drafts may differ, the emitted tokens do not.
    #[arg(long, env = "SPARKPLUG_MTP_REUSE_SELECTION", value_parser = boolean())]
    pub mtp_reuse_selection: bool,
    /// The most decoding slots one step program advances together; 1 runs a program per slot, one
    /// after the other. Greedy drafting keeps the same tokens. Residual sampling may change them.
    #[arg(long, env = "SPARKPLUG_STEP_BATCH", default_value_t = DEFAULT_STEP_BATCH, value_parser = clap::value_parser!(u32).range(1..=MAX_STEP_BATCH as i64))]
    pub step_batch: u32,
    /// With `--k-policy fixed`, and for requests that name their K: the most slots a step program makes
    /// so many drafts for; a larger one makes one draft a slot, which is faster (ADR-003). Greedy drafting keeps
    /// the same tokens. Residual sampling may change them.
    #[arg(long, env = "SPARKPLUG_MTP_FULL_BATCH", default_value_t = SPK_FULL_K_ENTRIES, value_parser = clap::value_parser!(u32).range(0..=MAX_STEP_BATCH as i64))]
    pub mtp_full_batch: u32,
    /// Send the experts' hidden activations of a prefill pass through a ring that fits the device's L2
    /// instead of writing all of them to memory first: 622 MiB less scratch. The tokens are the same
    /// either way.
    #[arg(long, env = "SPARKPLUG_EXPERT_RING", value_parser = boolean())]
    pub expert_ring: bool,
    /// Give the KV rows and indexer keys of a slot their addresses at start-up and their memory when a
    /// request reaches them, in chunks of 2 MiB, and give it back when the slot lets go of them. A start
    /// then takes none of that memory, and a request that finds none fails alone. The tokens are the same
    /// either way. Without effect unless the state is in device memory.
    #[arg(long, env = "SPARKPLUG_ON_DEMAND_KV", value_parser = boolean())]
    pub on_demand_kv: bool,
    /// LOSSY, and off unless asked for: prefill passes compute the dense matrices of
    /// these classes on the FP8 tensor core, which rounds their activations to E4M3 (three bits of
    /// mantissa). A cold prompt is read faster; its rows are no longer those of decode steps, the
    /// tokens can differ, and the kernels' parity bound does not hold for these matrices. `all` is the
    /// nine classes of matrices with 1,024 rows or more, `copy-free` the three stored as MXFP8
    /// (dsa.qkv_proj, dsa.o_proj, moe.latent_up); or name classes, with commas: gdp.wqkv_gate,
    /// gdp.o_proj, mlp.w1, mlp.w2, moe.shared.w1, moe.shared.w2. Decode steps are computed as without it.
    #[arg(long, env = "SPARKPLUG_PREFILL_FP8", default_value = "off", value_name = "off|all|copy-free|CLASSES")]
    pub prefill_fp8: PrefillFp8,
    #[command(flatten)]
    pub drafts: crate::wire::drafter::DraftArgs,
    /// Audit every N-th screened step against the full head (0: never); a step that disagrees is
    /// finished from the full logits and counted as a host step.
    #[arg(long, env = "SPARKPLUG_HEAD_AUDIT", default_value_t = sparkplug_core::engine::HeadConfig::default().audit_every)]
    pub head_audit: u32,
    /// Step programs as replayed CUDA graphs, or (`none`) launched kernel by kernel.
    #[arg(long, env = "SPARKPLUG_PRECAPTURE", default_value = "default")]
    pub precapture: PrecaptureArg,
    /// Turn off the default-on telemetry (histograms, span ring, /metrics series of ADR-007).
    #[arg(long, env = "SPARKPLUG_NO_TELEMETRY", value_parser = boolean())]
    pub no_telemetry: bool,
    /// JSONL flight recorder: one JSON object per span and per request (ADR-007).
    #[arg(long, env = "SPARKPLUG_TRACE_OUT", value_name = "FILE.jsonl", conflicts_with = "no_telemetry")]
    pub trace_out: Option<PathBuf>,
    /// Keep what the slots lose in this much RAM, taken at start-up; 0 is off. 1GiB holds 180,000
    /// tokens of KV rows.
    #[arg(long, env = "SPARKPLUG_RAM_TIER", value_name = "SIZE", default_value = "0", value_parser = parse_size)]
    pub ram_tier: u64,
    #[command(flatten)]
    pub ssd_cache: sparkplug_ssd_cache::flags::SsdCacheFlags,
    #[command(flatten)]
    pub vision: crate::vision::VisionArgs,
}

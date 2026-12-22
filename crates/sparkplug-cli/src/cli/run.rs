//! `sparkplug run`.
use std::path::PathBuf;

use clap::{Args, ValueEnum};

use super::EngineArgs;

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
    /// No chat template: the token a text of this model starts with, then the tokenised text.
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

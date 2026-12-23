//! Arguments for `sparkplug export-taps`.
use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::Args;
use sparkplug_eagle3::LogitDtype;

use super::EngineArgs;

#[derive(Debug, Args)]
pub struct ExportTapsArgs {
    /// Hybrid teacher artifact.
    #[arg(long, value_name = "FILE.splug")]
    pub model: PathBuf,
    /// One object per line with token_ids, tokens, prompt or text. Text uses raw tokenization with BOS.
    #[arg(long, value_name = "FILE.jsonl")]
    pub input: PathBuf,
    /// Directory for numbered SPK3TAPS shards, made if it is not there. One that holds a shard is refused.
    #[arg(long, value_name = "DIR")]
    pub output: PathBuf,
    /// Teacher predictions per token, capped at vocabulary size.
    #[arg(long, default_value = "64")]
    pub top_k: NonZeroUsize,
    /// Rotate after this many tokens, keeping the last sequence intact.
    #[arg(long, default_value = "262144")]
    pub shard_tokens: NonZeroUsize,
    /// Three increasing zero-based trunk indices ending at the final layer.
    #[arg(long, value_name = "L0,L1,LAST", default_value = "2,20,39", value_parser = layers)]
    pub taps: [u16; 3],
    #[arg(long, value_name = "bf16|f16", default_value = "bf16", value_parser = dtype)]
    pub logit_dtype: LogitDtype,
    /// Preserve raw BF16 captures without unit-RMS normalization.
    #[arg(long)]
    pub raw_taps: bool,
    /// Also write the wide residual behind these trunk layers, for a drafter that reads other taps (with --streams-out).
    #[arg(long, value_name = "L[,L...]", value_delimiter = ',', requires = "streams_out")]
    pub streams_after: Vec<u16>,
    /// Directory for `streams_after_LL.bf16`, 3·d BF16 values a token in the order of the input, and `streams.json`.
    #[arg(long, value_name = "DIR", requires = "streams_after")]
    pub streams_out: Option<PathBuf>,
    /// Stop after this many nonblank records.
    #[arg(long)]
    pub max_sequences: Option<NonZeroUsize>,
    /// The engine that reads the sequences: its taps are those of `serve` with the same flags.
    #[command(flatten)]
    pub engine: EngineArgs,
}

fn layers(s: &str) -> Result<[u16; 3], String> {
    let taps = crate::convert::parse_taps(s)?;
    if !taps.is_sorted_by(|a, b| a < b) {
        return Err("tap layers must be strictly increasing".into());
    }
    Ok(taps)
}

fn dtype(s: &str) -> Result<LogitDtype, String> {
    match s {
        "bf16" => Ok(LogitDtype::Bf16),
        "f16" => Ok(LogitDtype::F16),
        _ => Err("expected bf16 or f16".into()),
    }
}

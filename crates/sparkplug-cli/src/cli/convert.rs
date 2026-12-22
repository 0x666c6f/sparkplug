//! `sparkplug convert`.
use std::path::PathBuf;

use clap::Args;

#[derive(Debug, Args)]
pub struct ConvertArgs {
    /// Checkpoint directory: params.json, tekken.json, consolidated-*.safetensors — or, for a
    /// dense GQA model in Hugging Face's layout, config.json, tekken.json, model-*.safetensors.
    #[arg(long, value_name = "DIR")]
    pub from_safetensors: Option<PathBuf>,
    /// Checkpoint directory of Muse-Glimmer's DFlash-2 drafter, which then is a part of the artifact.
    #[arg(long, value_name = "DIR", requires = "from_safetensors")]
    pub drafter: Option<PathBuf>,
    /// CHW25V01 routed-expert file (required for recipe w25-int4-mxfp8).
    #[arg(long, value_name = "FILE")]
    pub w25: Option<PathBuf>,
    /// The tokens that are drafted. Without it a hybrid's artifact supports only K = 0, and Qwen4's draft
    /// layer drafts from the whole vocabulary.
    #[arg(long, value_name = "FILE.json")]
    pub shortlist: Option<PathBuf>,
    /// Plan-only stand-in for --shortlist in a dry run (default 44,800 for NemoChonk-Nano).
    #[arg(long, value_name = "N", requires = "dry_run")]
    pub shortlist_rows: Option<u64>,
    /// w25-int4-mxfp8 or mxfp4 (the hybrid), int4 (a dense GQA model), packed-int4 (Muse-Glimmer's INT4
    /// release, whose codes it keeps), fp8, nvfp4 or int4-fp8 (Qwen4 MoE); `auto` picks from the
    /// checkpoint: int4 without routed experts, packed-int4 for that release, fp8 or nvfp4 for Qwen4 MoE as
    /// it was released, w25-int4-mxfp8 for the hybrid.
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

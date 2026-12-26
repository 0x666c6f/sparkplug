//! `sparkplug convert`.
use std::path::PathBuf;

use clap::{ArgGroup, Args};

/// What only a graft uses, and what only a command that makes an artifact does. clap forgets what a flag `requires` once
/// that conflicts with another one: each conflict has to be said.
const GRAFT: [&str; 6] = ["eagle3", "vision_from", "base", "eagle3_fc", "eagle3_taps", "drop_base_cache"];
const MAKE: [&str; 12] = [
    "output",
    "recipe",
    "shortlist",
    "shortlist_first",
    "shortlist_rows",
    "threads",
    "dry_run",
    "reproducible",
    "no_verify",
    "no_q2_screen",
    "vision",
    "force",
];

#[derive(Debug, Args)]
#[command(group = ArgGroup::new("onto_base").args(["eagle3", "vision_from"]))]
pub struct ConvertArgs {
    /// Checkpoint directory: params.json, tekken.json, consolidated-*.safetensors — or, for a
    /// dense GQA model in Hugging Face's layout, config.json, tekken.json, model-*.safetensors.
    #[arg(long, value_name = "DIR", conflicts_with_all = GRAFT)]
    pub from_safetensors: Option<PathBuf>,
    /// Checkpoint directory of Muse-Glimmer's DFlash-2 drafter, which then is a part of the artifact.
    #[arg(long, value_name = "DIR", requires = "from_safetensors")]
    pub drafter: Option<PathBuf>,
    /// CHW25V01 file with the routed experts at 2.25 bits per weight: `auto` then picks recipe w25-int4-mxfp8, which cannot do
    /// without it.
    #[arg(long, value_name = "FILE")]
    pub w25: Option<PathBuf>,
    /// Token IDs to draft. Without a file or --shortlist-first a hybrid supports only K = 0. Without a file Qwen4's draft
    /// layer drafts from the whole vocabulary.
    #[arg(long, value_name = "FILE.json")]
    pub shortlist: Option<PathBuf>,
    /// Draft from the first N tokenizer IDs, starting at zero. For NemoChonk-Nano try 44800.
    /// N must be a positive multiple of 256 within the vocabulary.
    #[arg(long, value_name = "N", conflicts_with_all = ["shortlist", "shortlist_rows", "drafter"], conflicts_with_all = GRAFT)]
    pub shortlist_first: Option<u64>,
    /// Plan-only stand-in for --shortlist in a dry run (default 44,800 for NemoChonk-Nano).
    #[arg(long, value_name = "N", requires = "dry_run", conflicts_with = "shortlist")]
    pub shortlist_rows: Option<u64>,
    /// mxfp4 or w25-int4-mxfp8 (the hybrid), int4 (a dense GQA model), packed-int4 (Muse-Glimmer's INT4
    /// release, whose codes it keeps), fp8, nvfp4 or int4-fp8 (Qwen4 MoE); `auto` picks from the
    /// checkpoint: int4 without routed experts, packed-int4 for that release, fp8 or nvfp4 for Qwen4 MoE as
    /// it was released; for the hybrid mxfp4, which keeps the checkpoint's own experts at 4 bits, or with --w25
    /// w25-int4-mxfp8.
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
    /// Also write the checkpoint's image encoder, for `serve --vision`: 3.3 GB, in a section of their own that no other
    /// server reads. Without it the artifact is the one it was.
    #[arg(long, requires = "from_safetensors")]
    pub vision: bool,
    /// Replace the output if it exists, once the new artifact has verified.
    #[arg(long)]
    pub force: bool,
    /// Verify an existing artifact; exit 0 or 8, or 6 if a file cannot be read.
    #[arg(long, value_name = "FILE.splug", conflicts_with_all = MAKE, conflicts_with_all = GRAFT, conflicts_with_all = ["inspect", "json"])]
    pub verify: Option<PathBuf>,
    /// Print header, sections, tensors and provenance.
    #[arg(long, value_name = "FILE.splug", conflicts_with_all = MAKE, conflicts_with_all = GRAFT, conflicts_with_all = ["from_safetensors", "drafter", "w25"])]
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
        conflicts_with_all = ["from_safetensors", "drafter", "w25", "shortlist", "shortlist_rows", "recipe", "no_q2_screen", "vision", "verify", "inspect"]
    )]
    pub eagle3: Option<PathBuf>,
    /// Copy --base and add the image encoder from this directory of SafeTensors, of which nothing else is read. Every
    /// section of the base keeps its bytes.
    #[arg(
        long,
        value_name = "DIR",
        requires = "base",
        conflicts_with_all = ["from_safetensors", "drafter", "w25", "shortlist", "shortlist_rows", "recipe", "no_q2_screen", "vision", "verify", "inspect", "dry_run", "json"],
        conflicts_with_all = ["eagle3_fc", "eagle3_taps", "drop_base_cache"]
    )]
    pub vision_from: Option<PathBuf>,
    /// The artifact that --eagle3 or --vision-from starts from.
    #[arg(long, value_name = "FILE.splug", requires = "onto_base")]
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

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;
    use clap::{ArgAction, CommandFactory, Parser};

    use crate::cli::{Cli, Command};
    use crate::fail::USAGE;

    /// A flag is of use to a command, or refused with it: `--inspect` beside a conversion did the one, and not a word of the
    /// other. The flags are clap's own, so one that is added has to find its place here.
    #[test]
    fn every_flag_is_of_use_or_refused() {
        let commands = [
            ("--inspect a.splug", "json"),
            ("--verify a.splug --from-safetensors ck", "drafter w25"),
            (
                "--from-safetensors ck -o b.splug",
                "drafter w25 shortlist shortlist-first recipe threads dry-run reproducible no-verify no-q2-screen vision force json",
            ),
            (
                "--from-safetensors ck -o b.splug --dry-run",
                "drafter w25 shortlist shortlist-first shortlist-rows recipe threads reproducible no-verify no-q2-screen vision force json",
            ),
            ("--base a.splug --eagle3 d.st -o b.splug", "eagle3-fc eagle3-taps drop-base-cache threads dry-run reproducible no-verify force json"),
            ("--base a.splug --vision-from ck -o b.splug", "threads reproducible no-verify force"),
        ];
        let cli = Cli::command();
        for (command, uses) in commands {
            let argv = |more: &[&str]| {
                ["sparkplug", "convert"].iter().copied().chain(command.split(' ')).chain(more.iter().copied()).map(String::from).collect::<Vec<_>>()
            };
            assert!(Cli::try_parse_from(argv(&[])).is_ok(), "{command}");
            let mut taken = vec![];
            for flag in cli.find_subcommand("convert").unwrap().get_arguments() {
                let long = flag.get_long().unwrap();
                let typed = format!("--{long}");
                if command.replace("-o ", "--output ").split(' ').any(|word| word == typed) {
                    continue;
                }
                let value = match long {
                    "threads" | "shortlist-first" | "shortlist-rows" => "2",
                    "eagle3-fc" => "int4",
                    "eagle3-taps" => "0,1,2",
                    _ => "x",
                };
                let more = if matches!(flag.get_action(), ArgAction::SetTrue) { vec![typed.as_str()] } else { vec![typed.as_str(), value] };
                match Cli::try_parse_from(argv(&more)) {
                    Ok(_) => taken.push(long),
                    Err(e) => assert!(matches!(e.kind(), ErrorKind::ArgumentConflict | ErrorKind::MissingRequiredArgument), "{command} {more:?}: {e}"),
                }
            }
            let mut uses: Vec<&str> = uses.split(' ').collect();
            uses.sort_unstable();
            taken.sort_unstable();
            assert_eq!(taken, uses, "{command}");
        }
        for both in ["--shortlist a.json --shortlist-rows 2", "--shortlist-first 256 --shortlist a.json", "--shortlist-first 256 --shortlist-rows 256"] {
            let args = ["sparkplug", "convert", "--from-safetensors", "ck", "-o", "b.splug", "--dry-run"];
            let e = Cli::try_parse_from(args.into_iter().chain(both.split(' '))).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::ArgumentConflict, "{both}");
        }
        // What a conversion has to say it says in words. This is known before it looks for its checkpoint, which is not there.
        let Command::Convert(a) = Cli::parse_from(["sparkplug", "convert", "--from-safetensors", "/nonexistent", "-o", "b.splug", "--json"]).command else {
            panic!()
        };
        let f = crate::convert::run(a).unwrap_err();
        assert!(f.code == USAGE && f.message.contains("--json"), "{f:?}");
    }
}

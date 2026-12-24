//! `sparkplug run`.
use std::path::PathBuf;

use clap::{Args, ValueEnum};

use super::{parse_fraction, parse_share, parse_temperature, EngineArgs};

#[derive(Debug, Args)]
pub struct RunArgs {
    #[arg(env = "SPARKPLUG_MODEL", value_name = "ARTIFACT.splug")]
    pub artifact: PathBuf,
    /// The user message (stdin if neither this nor --prompt-file is given).
    #[arg(short, long, conflicts_with = "prompt_file")]
    pub prompt: Option<String>,
    #[arg(long, value_name = "FILE")]
    pub prompt_file: Option<PathBuf>,
    /// With --vision: a PNG or JPEG file that the message is about. More than one: say it again.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["raw", "interactive"])]
    pub image: Vec<PathBuf>,
    /// A chat: every line of stdin is a message, after that of -p or --prompt-file if there is one.
    /// /help lists the commands.
    #[arg(short, long, conflicts_with_all = ["raw", "json"])]
    pub interactive: bool,
    #[arg(long)]
    pub system: Option<String>,
    /// No chat template: the token a text of this model starts with, then the tokenised text.
    #[arg(long, conflicts_with_all = ["system", "reasoning_effort"])]
    pub raw: bool,
    /// The most tokens of an answer [default: 512, and what the context leaves with -i].
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub max_tokens: Option<u32>,
    #[arg(long, default_value_t = 1.0, value_parser = parse_temperature, allow_negative_numbers = true)]
    pub temperature: f32,
    #[arg(long, default_value_t = 1.0, value_parser = parse_share, allow_negative_numbers = true)]
    pub top_p: f32,
    #[arg(long, default_value_t = 0)]
    pub top_k: u32,
    #[arg(long, default_value_t = 0.005, value_parser = parse_fraction, allow_negative_numbers = true)]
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

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use sparkplug_core::SamplingParams;

    /// They are known before the model is, which takes seconds to load. What passes here the engine takes.
    #[test]
    fn a_number_that_no_answer_could_have_is_refused_with_the_command() {
        let parse = |flag: &str, value: &str| match Cli::try_parse_from(["sparkplug", "run", "m.splug", "-p", "x", flag, value]) {
            Ok(Cli { command: Command::Run(a), .. }) => {
                let s = SamplingParams { temperature: a.temperature, top_p: a.top_p, min_p: a.min_p, ..SamplingParams::greedy() };
                Ok(s.validate())
            }
            Ok(other) => panic!("{other:?}"),
            Err(e) => Err(e.to_string()),
        };
        let refused = [
            ("--temperature", &["nan", "inf", "1e39", "-1"][..], "the temperature is a finite number, 0 or more"),
            ("--top-p", &["nan", "0", "1.5", "-0.5"], "it is a share, above 0 and up to 1"),
            ("--min-p", &["nan", "1.5", "-0.5"], "it is a share, from 0 to 1"),
            ("--router-cum-mass", &["nan", "0", "90"], "it is a share, above 0 and up to 1"),
            ("--router-min-k", &["0"], "0 is not in 1.."),
            ("--max-tokens", &["0"], "0 is not in 1.."),
        ];
        for (flag, values, why) in refused {
            for value in values {
                let e = parse(flag, value).unwrap_err();
                assert!(e.contains(&format!("invalid value '{value}' for '{flag} <")) && e.contains(why), "{e}");
            }
        }
        for (flag, values) in [("--temperature", ["0", "1.5"]), ("--top-p", ["0.01", "1"]), ("--min-p", ["0", "1"]), ("--router-cum-mass", ["0.01", "1"])] {
            for value in values {
                assert_eq!(parse(flag, value), Ok(Ok(())), "{flag} {value}");
            }
        }
    }
}

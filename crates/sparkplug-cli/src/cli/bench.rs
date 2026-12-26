//! `sparkplug bench`.
use std::path::PathBuf;

use clap::{Args, ValueEnum};

use super::{parse_size, parse_temperature, EngineArgs};

#[derive(Debug, Args)]
pub struct BenchArgs {
    #[arg(value_name = "ARTIFACT.splug", required_unless_present = "url")]
    pub artifact: Option<PathBuf>,
    #[arg(long)]
    pub suite: Suite,
    /// Measure an OpenAI-compatible server over HTTP instead (suites decode, prefill, soak, smoothness).
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,
    /// The `model` sent to --url (default: the first the server lists).
    #[arg(long, value_name = "NAME")]
    pub model: Option<String>,
    /// Bearer token for --url.
    #[arg(long, env = "SPARKPLUG_API_KEY", hide_env_values = true, value_name = "KEY")]
    pub api_key: Option<String>,
    /// Exit 0 only if at least one gate was judged and all of them passed: 8 also when one is not
    /// established by this run, 4 when the backend cannot be judged (the reference backend). A gate that
    /// is judged and fails is exit code 8 without this flag too.
    #[arg(long)]
    pub gate: bool,
    /// Machine-readable results. If a suite fails, those of the suites before it, and why the run is
    /// `incomplete`.
    #[arg(long, value_name = "FILE.json")]
    pub report: Option<PathBuf>,
    /// The same results as Markdown.
    #[arg(long, value_name = "FILE.md")]
    pub report_md: Option<PathBuf>,
    /// Print deltas against a saved report, which --report may then replace.
    #[arg(long, value_name = "FILE.json")]
    pub compare: Option<PathBuf>,
    /// Record token digests for the public built-in exactness suite. Supply the payload BLAKE3
    /// of an artifact verified separately with `convert --verify`.
    #[arg(long, value_name = "VERIFIED_PAYLOAD_BLAKE3")]
    pub exactness_digests: Option<String>,
    /// Record the actual local decode token IDs and timing windows in the JSON report.
    #[arg(long, requires = "report", conflicts_with = "url")]
    pub record_decode_evidence: bool,
    /// The benchmark prompt inline (default: a fixed bench text).
    #[arg(long, conflicts_with = "prompt_file")]
    pub prompt: Option<String>,
    /// The benchmark prompt from a file.
    #[arg(long, value_name = "FILE")]
    pub prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_tokens: u32,
    /// Warm passes after the cold one; timed starts of cold-start; runs per prefill probe.
    #[arg(long, visible_alias = "passes", default_value_t = 5)]
    pub warm_passes: u32,
    /// One seed per warm pass. The first is that of the requests of the smoothness suite.
    #[arg(long, value_delimiter = ',', default_value = "42,43,44,45,46", value_name = "LIST")]
    pub seeds: Vec<u64>,
    /// Sampling temperature of the decode suite; `--suite all` also runs it at 0.6.
    #[arg(long, default_value_t = 0.0, value_parser = parse_temperature, allow_negative_numbers = true)]
    pub temperature: f32,
    /// Runs the decode suite once for each K of the list: 0, 1, 2, or auto for the engine's choice
    /// (default: once, at --mtp-k or at the server's own). In process each K has an engine of its own. The run
    /// ends before one that the machine has no memory left for, and keeps what it has measured.
    #[arg(long, value_delimiter = ',', env = "SPARKPLUG_BENCH_K", value_name = "LIST")]
    pub k: Vec<crate::bench::k::K>,
    /// Cold prefill probe lengths, in tokens.
    #[arg(long, value_delimiter = ',', default_value = "5960,8139", value_name = "LIST")]
    pub prefill_tokens: Vec<u32>,
    /// Soak length in seconds.
    #[arg(long, default_value_t = 1800, value_name = "SECS", value_parser = clap::value_parser!(u64).range(1..=u32::MAX as u64))]
    pub duration: u64,
    /// smoothness: how many streams write while other requests come, one stage for each.
    #[arg(long, value_delimiter = ',', default_value = "1,4,8", value_name = "LIST", value_parser = clap::value_parser!(u32).range(1..=64))]
    pub streams: Vec<u32>,
    /// Reference logits for model parity. Not there yet: the run ends with an error that says so.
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
    /// Pauses of 1, 4 and 8 streams while other requests come, what caused them, and what the prompt cache
    /// kept (needs --url).
    Smoothness,
    /// K = 2 against K = 0, token for token, at temperature 0 with the full head (gate G-X1).
    Exactness,
    All,
}

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    #[test]
    fn a_number_that_no_suite_could_use_is_refused_with_the_command() {
        let parse = |flag: &str, value: &str| match Cli::try_parse_from(["sparkplug", "bench", "x.splug", "--suite", "all", flag, value]) {
            Ok(Cli { command: Command::Bench(a), .. }) => Ok((a.temperature, a.max_tokens, a.duration)),
            Ok(other) => panic!("{other:?}"),
            Err(e) => Err(e.to_string()),
        };
        // `1e39` is a number, and too large for an `f32`.
        for value in ["nan", "inf", "1e39", "-1", "-0.1"] {
            let e = parse("--temperature", value).unwrap_err();
            assert!(e.contains(&format!("invalid value '{value}' for '--temperature <TEMPERATURE>': the temperature is a finite number, 0 or more")), "{e}");
        }
        for (flag, value) in [("--max-tokens", "0"), ("--duration", "0"), ("--duration", "4294967296"), ("--duration", "18446744073709551615")] {
            let e = parse(flag, value).unwrap_err();
            assert!(e.contains(&format!("invalid value '{value}' for '{flag} ")), "{e}");
        }
        assert_eq!(parse("--temperature", "0.6"), Ok((0.6, 256, 1800)));
        assert_eq!(parse("--max-tokens", "1"), Ok((0.0, 1, 1800)));
        assert_eq!(parse("--duration", "4294967295"), Ok((0.0, 256, 4_294_967_295)));
    }
}

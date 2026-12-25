//! Command-line definitions (API_AND_CLI.md §1–§5): a file for each command, and in [`engine`] the flags
//! that `serve`, `run`, `bench` and `export-taps` share.
pub mod bench;
pub mod convert;
pub mod doctor;
pub mod engine;
pub mod export_taps;
pub mod run;
pub mod serve;

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

pub use bench::{BenchArgs, Suite};
pub use convert::ConvertArgs;
pub use doctor::DoctorArgs;
pub use engine::{BackendChoice, EngineArgs, Mlock, PrecaptureArg, Residency};
pub use export_taps::ExportTapsArgs;
pub use run::{ReasoningEffort, RunArgs};
pub use serve::{EffortNoneArg, ReasoningEffortArg, ReasoningFieldArg, ServeArgs, StreamGranularityArg};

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
#[command(name = "sparkplug", version, long_version = LONG_VERSION, about = "LLM inference engine for the NVIDIA DGX Spark (GB10)")]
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
    /// Write what a 3-tap EAGLE-3 drafter is trained on: the trunk's taps and the model's predictions.
    ///
    /// Takes the engine flags of `run`: the taps are those of an engine started with them.
    ExportTaps(ExportTapsArgs),
    /// Say what would stop or slow `serve` on this machine, without starting it.
    ///
    /// Takes the flags of `serve`. Loads no weights and needs no GPU; the exit code is the one `serve`
    /// would end with.
    Doctor(DoctorArgs),
}

/// How a boolean flag reads its variable: `1`/`0` as well as `true`/`false` (API_AND_CLI.md §1.1),
/// `yes`/`no` and `on`/`off`. Every boolean with an `env` needs it: clap's own parser for a plain
/// `bool` knows `true` and `false` alone, and exits 2 on the `1` of an environment file.
pub(crate) fn boolean() -> clap::builder::BoolishValueParser {
    clap::builder::BoolishValueParser::new()
}

/// A byte count with an optional `KiB`, `MiB` or `GiB` suffix.
pub fn parse_size(s: &str) -> Result<u64, String> {
    let s = s.trim();
    let (num, mul) =
        [("GiB", 1u64 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)].iter().find_map(|(suf, m)| s.strip_suffix(suf).map(|n| (n.trim(), *m))).unwrap_or((s, 1));
    let n: u64 = num.parse().map_err(|_| format!("{s:?} is not a size (bytes, or KiB / MiB / GiB)"))?;
    n.checked_mul(mul).ok_or_else(|| format!("{s:?} overflows"))
}

/// A number that `fits`, as no NaN does; `rule` says which ones do.
fn number(s: &str, fits: impl Fn(f32) -> bool, rule: &str) -> Result<f32, String> {
    let n: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if !fits(n) {
        return Err(rule.into());
    }
    Ok(n)
}

/// `--temperature`. JSON has no NaN and no infinity: a server would be sent `null`, and sample at a temperature of its own.
fn parse_temperature(s: &str) -> Result<f32, String> {
    number(s, |t| t.is_finite() && t >= 0.0, "the temperature is a finite number, 0 or more")
}

/// A share that may be nothing: `--min-p`, `--fork-threshold`.
fn parse_fraction(s: &str) -> Result<f32, String> {
    number(s, |f| (0.0..=1.0).contains(&f), "it is a share, from 0 to 1")
}

/// A share of something that must not be lost altogether: `--top-p`, `--router-cum-mass`.
fn parse_share(s: &str) -> Result<f32, String> {
    number(s, |f| f > 0.0 && f <= 1.0, "it is a share, above 0 and up to 1")
}

#[cfg(test)]
mod tests {
    use super::engine::ProfileChoice;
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

    /// A flag that another command shares with `serve` has its variable (API_AND_CLI.md §1.1). These differ: four
    /// have only the name in common with one of `serve`, `bench` wants its artifact typed, and `--k` is its own.
    #[test]
    fn the_flags_of_the_other_commands_have_the_variables_of_serve() {
        use clap::CommandFactory;
        let cli = Cli::command();
        let variables = |command: &str| {
            let args = cli.find_subcommand(command).unwrap().get_arguments();
            args.map(|a| (a.get_long().unwrap_or(a.get_id().as_str()), a.get_env().and_then(|e| e.to_str()))).collect::<Vec<_>>()
        };
        let serve = variables("serve");
        let mut differ = Vec::new();
        for command in ["run", "bench", "convert", "doctor"] {
            for (flag, variable) in variables(command) {
                if variable != serve.iter().find(|(name, _)| *name == flag).and_then(|(_, variable)| *variable) {
                    differ.push((command, flag, variable));
                }
            }
        }
        let want = [
            ("bench", "artifact", None),
            ("bench", "k", Some("SPARKPLUG_BENCH_K")),
            ("bench", "max-concurrency", None),
            ("bench", "checkpoint-budget", None),
            ("convert", "drafter", None),
            ("convert", "vision", None),
        ];
        assert_eq!(differ, want);
    }

    fn engine_args(argv: &[&str]) -> EngineArgs {
        use clap::Parser;
        match Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}")).command {
            Command::Serve(a) => a.engine,
            Command::Run(a) => a.engine,
            Command::Bench(a) => a.engine,
            Command::ExportTaps(a) => a.engine,
            Command::Convert(_) => panic!("command has no engine flags"),
            Command::Doctor(a) => a.serve.engine,
        }
    }

    #[test]
    fn head_audit_defaults_and_overrides() {
        assert_eq!(engine_args(&["sparkplug", "serve", "m.splug"]).head_audit, 128);
        for n in [0, 1, 17] {
            assert_eq!(engine_args(&["sparkplug", "serve", "m.splug", "--head-audit", &n.to_string()]).head_audit, n);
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
    fn cpu_affinity_is_off_unless_somebody_asks_for_it() {
        use clap::Parser;
        use sparkplug_core::cpu_affinity::CpuAffinity;
        let commands: [&[&str]; 3] =
            [&["sparkplug", "serve", "m.splug"], &["sparkplug", "bench", "m.splug", "--suite", "decode"], &["sparkplug", "run", "m.splug", "-p", "x"]];
        for base in commands {
            let with = |value| base.iter().copied().chain(["--cpu-affinity", value]).collect::<Vec<&str>>();
            assert_eq!(engine_args(base).cpu_affinity, CpuAffinity::Off, "{base:?}");
            for (value, want) in [("off", CpuAffinity::Off), ("auto", CpuAffinity::Auto), ("5-9,15-19", CpuAffinity::List("5-9,15-19".parse().unwrap()))] {
                assert_eq!(engine_args(&with(value)).cpu_affinity, want, "{base:?}");
            }
            for (value, why) in
                [("", "the list is empty"), ("9-5", "the range `9-5` runs backwards"), ("5,,6", "nothing"), ("fast", "`fast` is neither a CPU nor")]
            {
                let refused = Cli::try_parse_from(with(value)).unwrap_err();
                let said = refused.to_string();
                assert_eq!(refused.exit_code(), 2, "{said}");
                assert!(said.contains("--cpu-affinity <off|auto|LIST>") && said.contains(why) && said.contains("such as 5-9,15-19"), "{said}");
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

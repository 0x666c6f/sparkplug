//! The `sparkplug` binary: serve, run, bench, convert (API_AND_CLI.md).
mod bench;
mod chat;
mod cli;
mod convert;
mod fail;
mod model;
#[cfg(feature = "cuda")]
mod residency;
mod run;
mod serve;

use std::process::ExitCode;

use clap::Parser;
use cli::{Cli, Command, LogFormat, LogLevel};
use fail::{Fail, DEVICE_UNSUPPORTED, UNCLASSIFIED, USAGE};

fn init_logging(level: LogLevel, format: LogFormat) {
    let level = match level {
        LogLevel::Error => "error",
        LogLevel::Warn => "warn",
        LogLevel::Info => "info",
        LogLevel::Debug => "debug",
        LogLevel::Trace => "trace",
    };
    let filter = tracing_subscriber::EnvFilter::new(level);
    let b = tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr);
    let _ = match format {
        LogFormat::Text => b.try_init(),
        LogFormat::Json => b.json().try_init(),
    };
}

fn dispatch(cli: Cli) -> fail::Result<u8> {
    if let Some(path) = &cli.config {
        return Err(Fail::new(USAGE, format!("--config {}: TOML configuration arrives in M1; use flags or SPARKPLUG_* environment variables", path.display())));
    }
    match cli.command {
        Command::Convert(a) => convert::run(a),
        Command::Run(a) => run::run(a),
        Command::Serve(a) => serve::run(a),
        Command::Bench(a) => match &a.url {
            Some(url) => Err(Fail::new(UNCLASSIFIED, format!("bench --url {url}: the HTTP driver arrives in M1"))),
            None if matches!(a.suite, cli::Suite::Decode) => bench::decode(a),
            #[cfg(feature = "cuda")]
            None if matches!(a.suite, cli::Suite::Residency) => residency::run(a),
            #[cfg(feature = "cuda")]
            None if matches!(a.suite, cli::Suite::Parity) => bench::parity(a),
            #[cfg(feature = "cuda")]
            None if matches!(a.suite, cli::Suite::Kernels) => bench::kernels(a),
            None if matches!(a.suite, cli::Suite::Residency | cli::Suite::Parity | cli::Suite::Kernels) => {
                Err(Fail::new(DEVICE_UNSUPPORTED, format!("bench --suite {:?} measures the CUDA backend: build with --features cuda", a.suite)))
            }
            None => Err(Fail::new(
                DEVICE_UNSUPPORTED,
                format!(
                    "bench --suite {:?} is not implemented yet (decode, kernels, parity and residency are; this build has cuda={})",
                    a.suite,
                    if sparkplug_cuda::compiled_with_cuda() { "on" } else { "off" }
                ),
            )),
        },
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    init_logging(cli.log_level, cli.log_format);
    match dispatch(cli) {
        Ok(code) => ExitCode::from(code),
        Err(f) => {
            eprintln!("sparkplug: {}", f.message);
            ExitCode::from(f.code)
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_string_carries_the_core_abi_version() {
        assert_eq!(env!("SPARKPLUG_ABI_VERSION"), sparkplug_core::backend::SPK_ABI_VERSION.to_string());
        assert!(crate::cli::LONG_VERSION.contains("abi 1"));
    }
}

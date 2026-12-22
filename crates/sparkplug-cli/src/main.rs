//! The `sparkplug` binary: serve, run, bench, convert (API_AND_CLI.md).
mod bench;
mod chat;
mod cli;
mod config;
mod convert;
mod doctor;
mod fail;
mod model;
#[cfg(feature = "cuda")]
mod residency;
mod run;
mod serve;
mod startup;

use std::io::IsTerminal;
use std::process::ExitCode;

use cli::{Cli, Color, Command, LogFormat, LogLevel};
use fail::Fail;

fn init_logging(level: LogLevel, format: LogFormat, color: Color) {
    let level = match level {
        LogLevel::Error => "error",
        LogLevel::Warn => "warn",
        LogLevel::Info => "info",
        LogLevel::Debug => "debug",
        LogLevel::Trace => "trace",
    };
    let filter = tracing_subscriber::EnvFilter::new(level);
    // Escape codes only where they are read as colours: a terminal, unless told otherwise.
    let ansi = match color {
        Color::Auto => std::io::stderr().is_terminal(),
        Color::Always => true,
        Color::Never => false,
    };
    let b = tracing_subscriber::fmt().with_env_filter(filter).with_ansi(ansi).with_writer(std::io::stderr);
    let _ = match format {
        LogFormat::Text => b.try_init(),
        LogFormat::Json => b.json().try_init(),
    };
}

fn dispatch(cli: Cli) -> fail::Result<u8> {
    match cli.command {
        Command::Convert(a) => convert::run(a),
        Command::Doctor(a) => doctor::run(a),
        Command::Run(a) => run::run(a),
        Command::Serve(a) => serve::run(a),
        Command::Bench(a) => bench::run(a),
    }
}

fn exit_with(f: Fail) -> ExitCode {
    eprintln!("sparkplug: {}", f.message);
    ExitCode::from(f.code)
}

fn main() -> ExitCode {
    startup::mark_process_start();
    let config::Parsed { cli, file } = match config::parse() {
        Ok(parsed) => parsed,
        Err(f) => return exit_with(f),
    };
    // The file is in the flags now. The servers `bench` starts get theirs from its command line, and
    // must not read the file a second time for the rest.
    std::env::remove_var("SPARKPLUG_CONFIG");
    init_logging(cli.log_level, cli.log_format, cli.color);
    if let (Some(path), Some(applied)) = (&cli.config, &file) {
        tracing::info!("{}: {}", path.display(), applied.summary());
    }
    match dispatch(cli) {
        Ok(code) => ExitCode::from(code),
        Err(f) => exit_with(f),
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

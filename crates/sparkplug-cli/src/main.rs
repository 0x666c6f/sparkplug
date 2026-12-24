//! The `sparkplug` binary: serve, run, bench, convert, export-taps, doctor (API_AND_CLI.md).
// The macros panic where they cannot write. `fail::print` makes that a failure, and `fail::say` gives the line up.
#![deny(clippy::print_stdout, clippy::print_stderr)]

mod bench;
mod chat;
mod chat_format;
mod cli;
mod config;
mod convert;
mod cpu_affinity;
mod doctor;
mod export_taps;
mod fail;
mod files;
mod flags;
mod interactive;
mod memory;
mod model;
#[cfg(feature = "cuda")]
mod residency;
mod run;
mod selfcheck;
mod serve;
mod startup;
mod vision;
mod wire;

use std::io::IsTerminal;
use std::process::ExitCode;

use cli::{Cli, Color, Command, LogFormat, LogLevel};
use fail::Fail;

/// Escape codes belong only where they are read as colours: on a terminal, unless told otherwise.
fn colours(color: Color) -> bool {
    match color {
        Color::Auto => std::io::stderr().is_terminal(),
        Color::Always => true,
        Color::Never => false,
    }
}

fn init_logging(level: LogLevel, format: LogFormat, ansi: bool) {
    let level = match level {
        LogLevel::Error => "error",
        LogLevel::Warn => "warn",
        LogLevel::Info => "info",
        LogLevel::Debug => "debug",
        LogLevel::Trace => "trace",
    };
    let filter = tracing_subscriber::EnvFilter::new(level);
    // Not its own errors: it says those with `eprintln!`, which panics where a line could not be written.
    let b = tracing_subscriber::fmt().with_env_filter(filter).with_ansi(ansi).with_writer(std::io::stderr).log_internal_errors(false);
    let _ = match format {
        LogFormat::Text => b.try_init(),
        LogFormat::Json => b.json().try_init(),
    };
}

fn dispatch(cli: Cli, colour: bool) -> fail::Result<u8> {
    match cli.command {
        Command::Convert(a) => convert::run(a),
        Command::ExportTaps(a) => export_taps::run(a),
        Command::Doctor(cli::DoctorArgs { bundle: Some(file), json, .. }) => doctor::bundle(&file, json),
        Command::Doctor(a) => doctor::run(a),
        Command::Run(a) => run::run(a, colour),
        Command::Serve(a) => serve::run(a),
        Command::Bench(a) => bench::run(a),
    }
}

fn exit_with(f: Fail) -> ExitCode {
    f.say();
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
    if let Some(path) = &cli.config {
        files::spare_config(path);
    }
    let colour = colours(cli.color);
    init_logging(cli.log_level, cli.log_format, colour);
    if let (Some(path), Some(applied)) = (&cli.config, &file) {
        tracing::info!("{}: {}", path.display(), applied.summary());
    }
    match dispatch(cli, colour) {
        Ok(code) => ExitCode::from(code),
        Err(f) => exit_with(f),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_string_carries_the_core_abi_version() {
        assert_eq!(env!("SPARKPLUG_ABI_VERSION"), sparkplug_core::backend::SPK_ABI_VERSION.to_string());
        assert!(crate::cli::LONG_VERSION.contains("abi 2"));
    }
}

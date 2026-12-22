//! `sparkplug doctor`.
use std::path::PathBuf;

use clap::Args;

use super::ServeArgs;

/// The command line of `serve`, looked at instead of run.
#[derive(Debug, Args)]
#[command(mut_arg("artifact", |a| a.required(false).help("The artifact to check; without one, the machine alone is looked at")))]
pub struct DoctorArgs {
    /// Print one JSON object instead of text.
    #[arg(long)]
    pub json: bool,
    /// Read a diagnostic bundle instead, and say what was wrong with the server it is from.
    #[arg(long, value_name = "FILE.tar.gz")]
    pub bundle: Option<PathBuf>,
    #[command(flatten)]
    pub serve: ServeArgs,
}

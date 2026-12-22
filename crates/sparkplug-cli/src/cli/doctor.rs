//! `sparkplug doctor`.
use clap::Args;

use super::ServeArgs;

/// The command line of `serve`, looked at instead of run.
#[derive(Debug, Args)]
#[command(mut_arg("artifact", |a| a.required(false).help("The artifact to check; without one, the machine alone is looked at")))]
pub struct DoctorArgs {
    /// Print one JSON object instead of text.
    #[arg(long)]
    pub json: bool,
    #[command(flatten)]
    pub serve: ServeArgs,
}

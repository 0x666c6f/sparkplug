//! The flags of `serve` for a server that runs for weeks without a person looking at it.
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use clap::Args;

use crate::cli::{boolean, parse_size};

/// `--self-check`: where the known answers come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelfCheckArg {
    /// From the file beside the artifact, if there is one.
    Auto,
    Off,
    File(PathBuf),
}

impl FromStr for SelfCheckArg {
    type Err = String;

    fn from_str(s: &str) -> Result<SelfCheckArg, String> {
        match s {
            "" => Err("auto, off, or the name of a file".into()),
            "auto" => Ok(SelfCheckArg::Auto),
            "off" => Ok(SelfCheckArg::Off),
            file => Ok(SelfCheckArg::File(file.into())),
        }
    }
}

#[derive(Debug, Args)]
pub struct GuardArgs {
    /// Prompts with known answers. The engine is asked for them before the server is ready, at every POST
    /// /selfcheck and at intervals; a wrong one ends the server with exit code 9. `auto` takes the file
    /// that has the artifact's name and ends in .selfcheck.json, if there is one
    #[arg(long, env = "SPARKPLUG_SELF_CHECK", value_name = "auto|off|FILE", default_value = "auto")]
    pub self_check: SelfCheckArg,
    /// Seconds between two self-checks of a running server; 0 leaves the ones at the start and on request.
    #[arg(long, env = "SPARKPLUG_SELF_CHECK_INTERVAL", value_name = "SECS", default_value_t = 3600)]
    pub self_check_interval: u64,
    /// Do not serve: ask the engine for the answers, write them into the file of --self-check, and exit. For
    /// a machine whose answers are known to be right; the checksums of all weights are verified first.
    #[arg(long, env = "SPARKPLUG_SELF_CHECK_RECORD", value_parser = boolean())]
    pub self_check_record: bool,
    /// Seconds an engine that has work may get nowhere before the server ends with exit code 9; 0 waits for
    /// ever [default: 120, and 0 on the reference backend]
    #[arg(long, env = "SPARKPLUG_STALL_TIMEOUT", value_name = "SECS")]
    pub stall_timeout: Option<u64>,
    /// Memory that stays free. A start that would not leave it ends with exit code 5; on the reference
    /// backend, whose slots take their memory when they are used, a request gets 429 instead [default:
    /// 2GiB, or 1/32 of the machine's memory if that is less]
    #[arg(long, env = "SPARKPLUG_MEMORY_RESERVE", value_name = "SIZE", value_parser = parse_size)]
    pub memory_reserve: Option<u64>,
    /// Seconds a request may wait for a slot before it gets 503; 0 waits for as long as its client does.
    #[arg(long, env = "SPARKPLUG_QUEUE_TIMEOUT", value_name = "SECS", default_value_t = 0)]
    pub queue_timeout: u64,
    /// The most a running server writes to --ssd-cache in a second, so that others can use the drive as
    /// well; 0 is no limit. A server that is shutting down saves as fast as it can.
    #[arg(long, env = "SPARKPLUG_SSD_CACHE_WRITE_RATE", value_name = "SIZE", default_value = "256MiB", value_parser = parse_size)]
    pub ssd_cache_write_rate: u64,
}

/// Until an engine on a device counts as hanging. Nothing it does takes a tenth of this.
const STALL_TIMEOUT: Duration = Duration::from_secs(120);

impl GuardArgs {
    /// How long the engine may get nowhere, on the reference backend or on a device. The reference backend may
    /// need longer than any limit for one step of a large model.
    pub fn stall_limit(&self, is_reference: bool) -> Option<Duration> {
        match self.stall_timeout {
            Some(secs) => (secs > 0).then(|| Duration::from_secs(secs)),
            None => (!is_reference).then_some(STALL_TIMEOUT),
        }
    }

    pub fn check_interval(&self) -> Option<Duration> {
        (self.self_check_interval > 0).then(|| Duration::from_secs(self.self_check_interval))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    fn guard(flags: &[&str]) -> Result<GuardArgs, clap::Error> {
        match Cli::try_parse_from(["sparkplug", "serve", "m.splug"].iter().chain(flags))?.command {
            Command::Serve(a) => Ok(a.guard),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_self_check_is_a_word_or_a_file() {
        let of = |flags: &[&str]| guard(flags).unwrap().self_check;
        assert_eq!(of(&[]), SelfCheckArg::Auto);
        assert_eq!(of(&["--self-check", "off"]), SelfCheckArg::Off);
        assert_eq!(of(&["--self-check", "answers.json"]), SelfCheckArg::File("answers.json".into()));
        assert_eq!(of(&["--self-check", "./off"]), SelfCheckArg::File("./off".into()), "a file may have any name");
        assert!(guard(&["--self-check", ""]).is_err());
    }

    #[test]
    fn a_device_has_a_stall_timeout_unless_it_is_told_otherwise() {
        let limit = |flags: &[&str], is_reference| guard(flags).unwrap().stall_limit(is_reference).map(|d| d.as_secs());
        assert_eq!((limit(&[], false), limit(&[], true)), (Some(120), None));
        assert_eq!((limit(&["--stall-timeout", "0"], false), limit(&["--stall-timeout", "7"], true)), (None, Some(7)));
        assert_eq!(guard(&[]).unwrap().check_interval(), Some(Duration::from_secs(3600)));
        assert_eq!(guard(&["--self-check-interval", "0"]).unwrap().check_interval(), None);
    }
}

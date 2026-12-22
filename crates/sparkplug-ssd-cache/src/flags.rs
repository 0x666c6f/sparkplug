//! `--ssd-cache` and `--ssd-cache-budget` (ADR-008, "Configuration"), as a group of arguments for a
//! command that opens an engine: `serve`, `run` and `bench` of the CLI.
//!
//! With the feature `flags` of this crate, a command takes both flags by one field,
//! `#[command(flatten)] pub ssd_cache: SsdCacheFlags`, and gives what [`SsdCacheFlags::config`]
//! returns to [`crate::SsdStatePool::open`].
use std::path::{Path, PathBuf};

use crate::SsdCacheConfig;

/// Where the SSD prefix cache is, and how large it may get.
#[derive(Clone, Debug, clap::Args)]
pub struct SsdCacheFlags {
    /// Keep the prefix cache on an SSD, in this directory: conversations resume after a restart.
    #[arg(long = "ssd-cache", env = "SPARKPLUG_SSD_CACHE", value_name = "DIR")]
    pub dir: Option<PathBuf>,
    /// Bytes the SSD prefix cache may occupy in its directory.
    #[arg(long = "ssd-cache-budget", env = "SPARKPLUG_SSD_CACHE_BUDGET", value_name = "SIZE", default_value = "64GiB", value_parser = parse_size)]
    pub budget: u64,
}

impl SsdCacheFlags {
    /// The directory and the configuration to open it with; `None` if no SSD prefix cache was asked
    /// for. [`crate::SsdPrefixCache::open`] takes them as well, on a thread of its own while the
    /// weights load.
    pub fn config(&self) -> Option<(&Path, SsdCacheConfig)> {
        let dir = self.dir.as_deref()?;
        Some((dir, SsdCacheConfig { budget_bytes: self.budget, ..Default::default() }))
    }
}

/// A size as the other flags take it: bytes, or a whole number of KiB, MiB or GiB.
fn parse_size(s: &str) -> Result<u64, String> {
    let units = [("GiB", 1u64 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)];
    let (number, unit) = units.iter().find_map(|(name, bytes)| Some((s.trim().strip_suffix(name)?, *bytes))).unwrap_or((s, 1));
    let number: u64 = number.trim().parse().map_err(|_| format!("{s:?} is not a size (bytes, or KiB / MiB / GiB)"))?;
    number.checked_mul(unit).ok_or_else(|| format!("{s:?} overflows"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    /// Serves a model.
    #[derive(Debug, Parser)]
    struct Serve {
        #[command(flatten)]
        ssd_cache: SsdCacheFlags,
    }

    fn serve(args: &[&str]) -> Result<SsdCacheFlags, clap::Error> {
        Serve::try_parse_from(["serve"].iter().chain(args)).map(|s| s.ssd_cache)
    }

    #[test]
    fn without_a_directory_there_is_no_ssd_prefix_cache() {
        let flags = serve(&[]).unwrap();
        assert!(flags.config().is_none());
        assert_eq!(flags.budget, SsdCacheConfig::default().budget_bytes, "the help text states the real default");
        // A budget alone, say in the environment of a service, asks for nothing.
        assert!(serve(&["--ssd-cache-budget", "1GiB"]).unwrap().config().is_none());
    }

    #[test]
    fn the_flags_say_where_and_how_much() {
        let flags = serve(&["--ssd-cache", "/var/lib/sparkplug", "--ssd-cache-budget", "8GiB"]).unwrap();
        let (dir, cfg) = flags.config().unwrap();
        assert_eq!(dir, Path::new("/var/lib/sparkplug"));
        assert_eq!(format!("{cfg:?}"), format!("{:?}", SsdCacheConfig { budget_bytes: 8 << 30, ..Default::default() }));
    }

    #[test]
    fn sizes_are_those_of_the_other_flags() {
        for (text, bytes) in [("64GiB", 64 << 30), ("32MiB", 32 << 20), ("7 KiB", 7 << 10), ("1234", 1234), (" 5 ", 5)] {
            assert_eq!(parse_size(text), Ok(bytes), "{text:?}");
        }
        for text in ["", "GiB", "4GB", "-1", "1.5GiB", "17179869184GiB"] {
            assert!(parse_size(text).is_err(), "{text:?}");
        }
        assert!(serve(&["--ssd-cache", "/x", "--ssd-cache-budget", "lots"]).is_err());
    }

    #[test]
    fn both_can_come_from_the_environment() {
        let command = Serve::command();
        command.clone().debug_assert();
        assert_eq!(command.get_about().unwrap().to_string(), "Serves a model", "the group must not describe the command");
        let env = |flag: &str| command.get_arguments().find(|a| a.get_long() == Some(flag)).and_then(|a| a.get_env()?.to_str());
        assert_eq!(env("ssd-cache"), Some("SPARKPLUG_SSD_CACHE"));
        assert_eq!(env("ssd-cache-budget"), Some("SPARKPLUG_SSD_CACHE_BUDGET"));
    }
}

//! Failures and their exit codes (API_AND_CLI.md §1.3).
use std::io::Write;

use sparkplug_core::error::{ArchError, BackendError, EngineError, StateError};
use sparkplug_format::FormatError;
use sparkplug_ssd_cache::SsdCacheError;

pub const OK: u8 = 0;
pub const UNCLASSIFIED: u8 = 1;
pub const USAGE: u8 = 2;
pub const INVALID_ARTIFACT: u8 = 3;
pub const DEVICE_UNSUPPORTED: u8 = 4;
pub const OUT_OF_MEMORY: u8 = 5;
pub const IO: u8 = 6;
pub const SOURCE_MISMATCH: u8 = 7;
pub const GATE_FAILED: u8 = 8;
pub const DEVICE_FAULT: u8 = 9;

/// A failure with the exit code it maps to.
#[derive(Debug, Clone)]
pub struct Fail {
    pub code: u8,
    pub message: String,
}

impl Fail {
    pub fn new(code: u8, message: impl Into<String>) -> Fail {
        Fail { code, message: message.into() }
    }
    pub fn usage(message: impl Into<String>) -> Fail {
        Fail::new(USAGE, message)
    }
    /// The last line on stderr.
    pub fn say(&self) {
        say(format_args!("sparkplug: {}", self.message));
    }
}

/// A line on stderr. If it cannot be written it is lost: `eprintln!` would panic, and the exit code of a server
/// whose log is on a full disk would be that of the panic.
pub fn say(line: impl std::fmt::Display) {
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

/// Ends the process now. Nothing is waited for: not a thread that hangs in the driver, and not what the driver
/// does when a process exits.
pub fn leave(code: u8) -> ! {
    // SAFETY: `_exit` takes nothing but the code, and does not return.
    unsafe { libc::_exit(code.into()) }
}

pub type Result<T> = std::result::Result<T, Fail>;

impl From<FormatError> for Fail {
    fn from(e: FormatError) -> Fail {
        let code = match &e {
            FormatError::Io(_) => IO,
            FormatError::Inventory(_) => SOURCE_MISMATCH,
            FormatError::Unsupported(_) => DEVICE_UNSUPPORTED,
            FormatError::BadMagic | FormatError::Version(_) | FormatError::Truncated(_) | FormatError::Checksum(_) | FormatError::Invalid(_) => {
                INVALID_ARTIFACT
            }
        };
        Fail::new(code, e.to_string())
    }
}

impl From<BackendError> for Fail {
    fn from(e: BackendError) -> Fail {
        let code = match &e {
            BackendError::Unsupported(_) => DEVICE_UNSUPPORTED,
            BackendError::OutOfMemory(_) => OUT_OF_MEMORY,
            _ => DEVICE_FAULT,
        };
        Fail::new(code, e.to_string())
    }
}

impl From<ArchError> for Fail {
    fn from(e: ArchError) -> Fail {
        match e {
            ArchError::Backend(b) => b.into(),
            ArchError::Unsupported(m) => Fail::new(DEVICE_UNSUPPORTED, m),
            other => Fail::new(INVALID_ARTIFACT, other.to_string()),
        }
    }
}

impl From<StateError> for Fail {
    fn from(e: StateError) -> Fail {
        Fail::new(OUT_OF_MEMORY, e.to_string())
    }
}

/// `--ssd-cache`: the operator asked for it, so a directory that cannot be used fails the start.
impl From<SsdCacheError> for Fail {
    fn from(e: SsdCacheError) -> Fail {
        let code = if matches!(e, SsdCacheError::Config(_)) { USAGE } else { IO };
        Fail::new(code, e.to_string())
    }
}

impl From<EngineError> for Fail {
    fn from(e: EngineError) -> Fail {
        let code = match &e {
            EngineError::Config(_) => USAGE,
            // A numeric fault ends its request and not the engine. But whoever hears of it here has asked for nothing else.
            EngineError::Device(_) | EngineError::Numeric(_) => DEVICE_FAULT,
            EngineError::Arch(_) => INVALID_ARTIFACT,
            EngineError::Stopped => UNCLASSIFIED,
        };
        Fail::new(code, e.to_string())
    }
}

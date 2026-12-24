//! Failures and their exit codes (API_AND_CLI.md §1.3).
use std::fmt::Display;
use std::io::Write;

use sparkplug_core::error::{ArchError, BackendError, EngineError, Rejected, StateError};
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
    /// The failure of `flag`, whose value the message begins with.
    pub fn of(self, flag: &str) -> Fail {
        Fail { message: format!("{flag} {}", self.message), ..self }
    }
    /// The last line on stderr.
    pub fn say(&self) {
        say(format_args!("sparkplug: {}", self.message));
    }
}

/// A line on stderr. If it cannot be written it is lost: `eprintln!` would panic, and the exit code of a server
/// whose log is on a full disk would be that of the panic.
pub fn say(line: impl Display) {
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

/// `text` on stdout, all of it and now. It is what the command was asked for, so a command that cannot write it has
/// failed: `println!` would panic, and whoever ignores the error calls half a file a success.
pub fn print(text: impl Display) -> Result<()> {
    let mut out = std::io::stdout().lock();
    out.write_all(text.to_string().as_bytes()).and_then(|()| out.flush()).map_err(|e| Fail::new(IO, format!("stdout: {e}")))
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
            // The device's, while the weights were placed: not a file that cannot be read.
            FormatError::OutOfMemory(_) => OUT_OF_MEMORY,
            FormatError::Device(_) => DEVICE_FAULT,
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
        match e {
            // The device refused, and not only for want of memory.
            StateError::Backend(b) => b.into(),
            StateError::Exhausted(_) | StateError::NoPages { .. } => Fail::new(OUT_OF_MEMORY, e.to_string()),
        }
    }
}

/// `--ssd-cache`: the operator asked for it, so a directory that cannot be used fails the start.
impl From<SsdCacheError> for Fail {
    fn from(e: SsdCacheError) -> Fail {
        let code = if matches!(e, SsdCacheError::Config(_)) { USAGE } else { IO };
        Fail::new(code, e.to_string())
    }
}

/// What an engine says of its error, without the name of the variant that `Display` puts around it.
pub fn message_of(e: &EngineError) -> &str {
    match e {
        EngineError::Device(why) | EngineError::Numeric(why) | EngineError::Config(why) | EngineError::Arch(why) | EngineError::OutOfMemory(why) => why,
        EngineError::TooManyPictures { .. } => "more pictures than --vision-max-new-pictures lets one request have the image encoder read",
        EngineError::Stopped => "the engine has stopped",
    }
}

impl From<EngineError> for Fail {
    fn from(e: EngineError) -> Fail {
        let code = match &e {
            EngineError::Config(_) | EngineError::TooManyPictures { .. } => USAGE,
            // A numeric fault ends its request and not the engine. But whoever hears of it here has asked for nothing else.
            EngineError::Device(_) | EngineError::Numeric(_) => DEVICE_FAULT,
            EngineError::Arch(_) => INVALID_ARTIFACT,
            // The request's alone: the engine goes on, and a shorter prompt or a later moment may find the memory.
            EngineError::OutOfMemory(_) => OUT_OF_MEMORY,
            EngineError::Stopped => UNCLASSIFIED,
        };
        Fail::new(code, message_of(&e))
    }
}

/// A request that a command makes of its flags. Only what is wrong with the flags is a usage error. An engine that takes no
/// more requests has failed: no command stops its engine before the last one.
impl From<Rejected> for Fail {
    fn from(e: Rejected) -> Fail {
        match e {
            Rejected::TooLong { prompt, max_context } => {
                Fail::usage(format!("the prompt is {prompt} tokens long: it and an answer do not fit into a context of {max_context}"))
            }
            Rejected::Invalid(why) => Fail::usage(why),
            Rejected::QueueFull => Fail::new(UNCLASSIFIED, "the queue of the engine is full"),
            Rejected::NotAccepting => Fail::new(DEVICE_FAULT, message_of(&EngineError::Stopped)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exit_code_says_whose_fault_it_is() {
        let of = |f: Fail| (f.code, f.message);
        // A device that has no memory for the weights, or fails under them, used to end a start with 6, as a file
        // that cannot be read does.
        assert_eq!(of(FormatError::OutOfMemory("OutOfMemory(4096)".into()).into()).0, OUT_OF_MEMORY);
        assert_eq!(of(FormatError::Device("Device(\"cudaMemcpy\")".into()).into()).0, DEVICE_FAULT);
        assert_eq!(of(FormatError::Io("m.splug: No such file or directory".into()).into()).0, IO);
        assert_eq!(of(StateError::Exhausted("no slot".into()).into()).0, OUT_OF_MEMORY);
        assert_eq!(of(StateError::NoPages { needed: 9, available: 4 }.into()).0, OUT_OF_MEMORY);
        assert_eq!(of(StateError::Backend(BackendError::OutOfMemory(7)).into()).0, OUT_OF_MEMORY);
        assert_eq!(of(StateError::Backend(BackendError::Unsupported("a pool".into())).into()).0, DEVICE_UNSUPPORTED);

        assert_eq!(of(EngineError::Config("--mtp-k 9".into()).into()), (USAGE, "--mtp-k 9".into()));
        assert_eq!(of(EngineError::Numeric("non-finite logits".into()).into()), (DEVICE_FAULT, "non-finite logits".into()));
        assert_eq!(of(EngineError::Stopped.into()), (UNCLASSIFIED, "the engine has stopped".into()));
        assert_eq!(of(EngineError::OutOfMemory("no memory for 4096 positions".into()).into()), (OUT_OF_MEMORY, "no memory for 4096 positions".into()));

        let too_long = Rejected::TooLong { prompt: 4096, max_context: 4096 };
        assert_eq!(of(too_long.into()), (USAGE, "the prompt is 4096 tokens long: it and an answer do not fit into a context of 4096".into()));
        assert_eq!(of(Rejected::Invalid("empty prompt".into()).into()), (USAGE, "empty prompt".into()));
        assert_eq!(of(Rejected::NotAccepting.into()), (DEVICE_FAULT, "the engine has stopped".into()), "nothing is wrong with the flags");
        assert_eq!(of(Fail::new(IO, "x.jsonl: no room").of("--trace-out")), (IO, "--trace-out x.jsonl: no room".into()));
    }
}

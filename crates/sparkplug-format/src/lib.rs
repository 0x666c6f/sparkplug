//! The `.splug` artifact: byte layout, quantizers, the converter, the readers and the tokenizer
//! (WEIGHT_FORMAT.md). Every byte offset, alignment and checksum lives here.
pub mod chat;
pub mod checksum;
pub mod contents;
pub mod convert;
pub mod finite;
pub mod fixture;
pub mod formats;
pub mod header;
pub mod image;
pub mod memstore;
pub mod pagecache;
pub mod reader;
pub mod tables;
pub mod tekken;
pub mod tokenizer_json;
pub mod toktab;

pub use convert::{convert, dry_run, verify, verify_with_drafter, ConvertOptions, ConvertReport, Plan, VerifyReport, VerifySources};
pub use memstore::MemStore;
pub use reader::{Artifact, LoadReport, MlockPolicy, MmapStore, OpenOptions, ResidencyPolicy, Validation};
pub use tekken::Tekken;
pub use toktab::TokTab;

/// Every failure of the format crate. `Inventory` errors are the converter's exit code 7.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    Io(String),
    BadMagic,
    Version(u32),
    Truncated(String),
    Checksum(String),
    Invalid(String),
    /// The checkpoint, W25 file or shortlist differs from what the architecture declares.
    Inventory(String),
    Unsupported(String),
    /// A device has no memory left for the weights. The file is not at fault.
    OutOfMemory(String),
    /// A device failed while weights were placed on it or taken off it. The file is not at fault.
    Device(String),
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FormatError::Io(s) => write!(f, "I/O error: {s}"),
            FormatError::BadMagic => write!(f, "not a .splug file (bad magic)"),
            FormatError::Version(v) => write!(f, "unsupported .splug major version {v}"),
            FormatError::Truncated(s) => write!(f, "truncated: {s}"),
            FormatError::Checksum(s) => write!(f, "checksum mismatch: {s}"),
            FormatError::Invalid(s) => write!(f, "invalid artifact: {s}"),
            FormatError::Inventory(s) => write!(f, "input inventory: {s}"),
            FormatError::Unsupported(s) => write!(f, "unsupported: {s}"),
            FormatError::OutOfMemory(s) => write!(f, "the device is out of memory, the file is not at fault: {s}"),
            FormatError::Device(s) => write!(f, "the device failed, the file is not at fault: {s}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl FormatError {
    pub fn io(ctx: impl std::fmt::Display, e: std::io::Error) -> FormatError {
        FormatError::Io(format!("{ctx}: {e}"))
    }
}

impl From<FormatError> for sparkplug_core::WeightError {
    fn from(e: FormatError) -> Self {
        sparkplug_core::WeightError::Invalid(e.to_string())
    }
}

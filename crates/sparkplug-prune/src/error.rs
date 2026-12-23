//! The one error type of the crate.

/// Every failure of the pruning crate. The variants mirror `sparkplug_format::FormatError` so
/// that a caller can map one onto the other without losing the class of the failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PruneError {
    Io(String),
    /// Not a prune pack, a `.splug` artifact or a SafeTensors shard.
    BadMagic(String),
    /// A major version this reader does not know.
    Version(u32),
    Truncated(String),
    Checksum(String),
    /// Structurally wrong bytes: bad offsets, alignment, counts, non-zero padding.
    Invalid(String),
    /// A geometry or payload kind the codec cannot represent.
    Unsupported(String),
    /// The mask would change the function of the payload and lossless pruning was requested.
    NotLossless(String),
}

impl std::fmt::Display for PruneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PruneError::Io(s) => write!(f, "I/O error: {s}"),
            PruneError::BadMagic(s) => write!(f, "bad magic: {s}"),
            PruneError::Version(v) => write!(f, "unsupported prune pack major version {v}"),
            PruneError::Truncated(s) => write!(f, "truncated: {s}"),
            PruneError::Checksum(s) => write!(f, "checksum mismatch: {s}"),
            PruneError::Invalid(s) => write!(f, "invalid: {s}"),
            PruneError::Unsupported(s) => write!(f, "unsupported: {s}"),
            PruneError::NotLossless(s) => write!(f, "not lossless: {s}"),
        }
    }
}

impl std::error::Error for PruneError {}

impl PruneError {
    pub fn io(ctx: impl std::fmt::Display, e: std::io::Error) -> PruneError {
        PruneError::Io(format!("{ctx}: {e}"))
    }

    pub fn invalid(msg: impl Into<String>) -> PruneError {
        PruneError::Invalid(msg.into())
    }

    pub fn unsupported(msg: impl Into<String>) -> PruneError {
        PruneError::Unsupported(msg.into())
    }

    /// The same failure, saying where it happened. It stays in its class: a disk that fails under one
    /// expert is an I/O error, and not an invalid checkpoint.
    pub fn within(self, place: impl std::fmt::Display) -> PruneError {
        let at = |s: String| format!("{place}: {s}");
        match self {
            PruneError::Io(s) => PruneError::Io(at(s)),
            PruneError::BadMagic(s) => PruneError::BadMagic(at(s)),
            PruneError::Version(v) => PruneError::Version(v),
            PruneError::Truncated(s) => PruneError::Truncated(at(s)),
            PruneError::Checksum(s) => PruneError::Checksum(at(s)),
            PruneError::Invalid(s) => PruneError::Invalid(at(s)),
            PruneError::Unsupported(s) => PruneError::Unsupported(at(s)),
            PruneError::NotLossless(s) => PruneError::NotLossless(at(s)),
        }
    }
}

pub type Result<T> = std::result::Result<T, PruneError>;

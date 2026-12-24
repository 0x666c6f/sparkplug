//! The crash-safe persistent SSD prefix cache (ADR-008, `--ssd-cache DIR`).
//!
//! Prefix nodes — a KV strip per checkpoint-grid position, a GDP checkpoint at restore points — are
//! appended to log segments and exist only once an fsync'd manifest transaction names them. Every
//! byte read back is verified before it reaches a slot.
#[cfg(any(feature = "flags", test))]
pub mod flags;
pub mod format;
mod index;
pub mod key;
#[cfg(unix)]
pub mod os;
pub mod pool;
pub mod sha256;
pub mod sim;
pub mod store;
pub mod testing;
pub mod vfs;

pub use format::{Kind, Layout};
pub use key::{Key, Namespace, NamespaceBuilder};
pub use pool::{SsdMonitor, SsdPoolStats, SsdStatePool};
pub use store::{
    Chunk, Entry, Held, IoMode, Observer, OpenReport, Receipt, Restore, RestoreError, RestoreSink, SpillTxn, SsdCacheConfig, SsdPrefixCache, Stats,
};

/// Why the SSD prefix cache could not be opened or configured. Nothing at run time returns this to the
/// engine: once open, a failure is a miss and a counter. Only [`SsdPrefixCache::distrust`] can fail, for
/// whoever ends the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsdCacheError {
    Io(String),
    /// The filesystem has no room for what an open has to write.
    Full(String),
    /// The directory exists, is not empty and is not an SSD prefix cache directory.
    NotACacheDir(String),
    /// Another process holds this namespace.
    Locked(String),
    Config(String),
    Unsupported(String),
}

impl std::fmt::Display for SsdCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SsdCacheError::Io(s) => write!(f, "SSD prefix cache I/O error: {s}"),
            SsdCacheError::Full(s) => write!(f, "SSD prefix cache: no room: {s}"),
            SsdCacheError::NotACacheDir(s) => write!(f, "not an SSD prefix cache directory: {s}"),
            SsdCacheError::Locked(s) => write!(f, "SSD prefix cache is in use: {s}"),
            SsdCacheError::Config(s) => write!(f, "SSD prefix cache configuration: {s}"),
            SsdCacheError::Unsupported(s) => write!(f, "SSD prefix cache: unsupported: {s}"),
        }
    }
}

impl std::error::Error for SsdCacheError {}

impl SsdCacheError {
    pub fn io(ctx: impl std::fmt::Display, e: std::io::Error) -> SsdCacheError {
        let what = format!("{ctx}: {e}");
        if is_full(&e) {
            SsdCacheError::Full(what)
        } else {
            SsdCacheError::Io(what)
        }
    }
}

/// Whether an operation failed for want of room, which says nothing against the drive.
pub(crate) fn is_full(e: &std::io::Error) -> bool {
    use std::io::ErrorKind::{FileTooLarge, QuotaExceeded, StorageFull};
    matches!(e.kind(), StorageFull | QuotaExceeded | FileTooLarge)
}

/// Whether it may succeed once something has been given up. A limit on the length of a file stays where it is.
pub(crate) fn wants_room(e: &std::io::Error) -> bool {
    is_full(e) && e.kind() != std::io::ErrorKind::FileTooLarge
}

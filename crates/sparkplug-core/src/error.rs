//! Error types of the core interfaces.
use std::fmt;

macro_rules! simple_error {
    ($name:ident) => {
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Debug::fmt(self, f)
            }
        }
        impl std::error::Error for $name {}
    };
}

/// Errors of a [`crate::Backend`].
#[derive(Debug, Clone, PartialEq)]
pub enum BackendError {
    /// A launcher or runtime call failed on the device (SPK_E_CUDA / SPK_E_FAULT).
    Device(String),
    /// The call is not supported by this backend or device (SPK_E_UNSUPPORTED).
    Unsupported(String),
    /// Out of memory (SPK_E_OOM).
    OutOfMemory(u64),
    /// Impossible shape or pointer (SPK_E_INVALID).
    Invalid(String),
    /// Graph capture failed (SPK_E_CAPTURE).
    Capture(String),
}
simple_error!(BackendError);

/// Errors of a [`crate::WeightStore`].
#[derive(Debug, Clone, PartialEq)]
pub enum WeightError {
    Missing { role: u16, layer: Option<u16> },
    Invalid(String),
}
simple_error!(WeightError);

/// Errors of a [`crate::ModelArch`].
#[derive(Debug, Clone, PartialEq)]
pub enum ArchError {
    MissingTensor(String),
    BadShape(String),
    Unsupported(String),
    Backend(BackendError),
}
simple_error!(ArchError);

impl From<BackendError> for ArchError {
    fn from(e: BackendError) -> Self {
        ArchError::Backend(e)
    }
}
impl From<WeightError> for ArchError {
    fn from(e: WeightError) -> Self {
        ArchError::MissingTensor(e.to_string())
    }
}

/// Errors of a [`crate::StatePool`].
#[derive(Debug, Clone, PartialEq)]
pub enum StateError {
    Exhausted(String),
    /// The pool of KV pages (ADR-017) has fewer pages for the caller than it needs, with everything idle given
    /// up. Nothing was changed: there may be enough once a running request has ended.
    NoPages {
        needed: u32,
        available: u32,
    },
    Backend(BackendError),
}
simple_error!(StateError);

impl From<BackendError> for StateError {
    fn from(e: BackendError) -> Self {
        StateError::Backend(e)
    }
}

/// Errors reported by the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    /// A device fault: a non-zero status, a panic on the engine thread, or numeric faults that keep coming. The
    /// engine moves to `Failed`.
    Device(String),
    /// A numeric fault: the logits of this request were not numbers (NUMERIC_FAULT). It ends the request and nothing
    /// else.
    Numeric(String),
    /// The machine had no memory left for the state of this request. It ends the request and nothing else: the
    /// engine and the other requests go on.
    OutOfMemory(String),
    /// The image encoder would have to read more pictures for this request than it does for one
    /// (`EngineConfig::max_new_pictures`). It ends the request and nothing else.
    TooManyPictures { new: u32, most: u32 },
    /// The configuration cannot be served.
    Config(String),
    /// Binding the architecture failed.
    Arch(String),
    /// The engine thread is gone.
    Stopped,
}
simple_error!(EngineError);

impl From<BackendError> for EngineError {
    fn from(e: BackendError) -> Self {
        EngineError::Device(e.to_string())
    }
}
impl From<ArchError> for EngineError {
    fn from(e: ArchError) -> Self {
        match e {
            ArchError::Backend(b) => EngineError::Device(b.to_string()),
            other => EngineError::Arch(other.to_string()),
        }
    }
}
impl From<StateError> for EngineError {
    fn from(e: StateError) -> Self {
        match e {
            StateError::Backend(b) => EngineError::Device(b.to_string()),
            other => EngineError::Config(other.to_string()),
        }
    }
}
impl From<crate::profile::ProfileError> for EngineError {
    fn from(e: crate::profile::ProfileError) -> Self {
        EngineError::Config(e.to_string())
    }
}

/// Why `Engine::submit` refused a request.
#[derive(Debug, Clone, PartialEq)]
pub enum Rejected {
    /// The FIFO queue is full (HTTP 429).
    QueueFull,
    /// The engine is not `Ready` or `Busy`.
    NotAccepting,
    /// The prompt plus at least one generated token does not fit the context.
    TooLong { prompt: usize, max_context: u32 },
    /// The request is malformed (empty prompt, bad sampling parameters).
    Invalid(String),
}
simple_error!(Rejected);

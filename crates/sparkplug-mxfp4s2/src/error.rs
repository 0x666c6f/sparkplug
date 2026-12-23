//! Why a tensor is refused, and where it is wrong: the field of its descriptor, or the expert and the row.
use std::fmt;

use sparkplug_core::weights::TensorFormat;
use sparkplug_format::FormatError;

/// What is wrong with a tensor of format 22, or with the `MXFP4` one that is to become one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S2Error {
    /// The matrices of an expert are not whole blocks of 32 columns.
    Geometry { n_mid: usize, k_lat: usize },
    /// So many experts of this shape have more bytes than a 64-bit size can say.
    TooLarge { experts: u64, n_mid: usize, k_lat: usize },
    /// A field of the descriptor is not the one that `format` has for the shape.
    Field { format: TensorFormat, field: &'static str, got: u64, want: u64 },
    /// There are not as many bytes as the descriptor says.
    Size { got: u64, want: u64 },
    /// The record of one expert is damaged.
    Record { expert: usize, fault: RecordFault },
}

/// What is wrong behind the `MXFP4` planes of a record. `want` is what the exponents in those planes pack to, so
/// the damage is there or in what was packed: a record does not say which.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordFault {
    /// The word of a row of W1.
    W1Word { row: usize, got: u64, want: u64 },
    /// The base of a row of W2.
    W2Base { row: usize, got: u8, want: u8 },
    /// A delta byte of a row of W2, that of blocks `lane`, `lane + 32`, `lane + 64` and `lane + 96`.
    W2Deltas { row: usize, lane: usize, got: u8, want: u8 },
    /// Byte `at` of the record is behind the S2 region and not zero.
    Padding { at: usize, got: u8 },
}

impl S2Error {
    /// The same about the tensor `name`, as an error of `sparkplug-format`.
    pub fn in_tensor(self, name: &str) -> FormatError {
        let message = format!("{name}: {self}");
        match self {
            S2Error::Geometry { .. } | S2Error::TooLarge { .. } | S2Error::Field { .. } => FormatError::Invalid(message),
            S2Error::Size { .. } => FormatError::Truncated(message),
            S2Error::Record { fault, .. } => fault.with(message),
        }
    }
}

impl RecordFault {
    /// A region that contradicts the exponents is to `sparkplug-format` what a wrong checksum is; padding contradicts
    /// nothing.
    fn with(self, message: String) -> FormatError {
        match self {
            RecordFault::W1Word { .. } | RecordFault::W2Base { .. } | RecordFault::W2Deltas { .. } => FormatError::Checksum(message),
            RecordFault::Padding { .. } => FormatError::Invalid(message),
        }
    }
}

impl From<RecordFault> for FormatError {
    fn from(fault: RecordFault) -> FormatError {
        fault.with(fault.to_string())
    }
}

impl fmt::Display for S2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            S2Error::Geometry { n_mid, k_lat } => write!(f, "MXFP4 geometry [{n_mid}, {k_lat}]: both must be multiples of 32, and not 0"),
            S2Error::TooLarge { experts, n_mid, k_lat } => write!(f, "[{experts}, {n_mid}, {k_lat}] in MXFP4_S2 has more bytes than 64 bits can count"),
            S2Error::Field { format, field, got, want } => write!(f, "{field} is {got}, {} has {want} there", format.name()),
            S2Error::Size { got, want } => write!(f, "{got} of {want} bytes"),
            S2Error::Record { expert, fault } => write!(f, "expert {expert}: {fault}"),
        }
    }
}

impl fmt::Display for RecordFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecordFault::W1Word { row, got, want } => write!(f, "S2 region: the word of W1 row {row} is {got:#x}, its exponents pack to {want:#x}"),
            RecordFault::W2Base { row, got, want } => write!(f, "S2 region: the base of W2 row {row} is {got}, its exponents pack to {want}"),
            RecordFault::W2Deltas { row, lane, got, want } => {
                write!(f, "S2 region: delta byte {lane} of W2 row {row} is {got:#04x}, its exponents pack to {want:#04x}")
            }
            RecordFault::Padding { at, got } => write!(f, "byte {at} of the MXFP4_S2 record is padding and {got:#04x}, not 0"),
        }
    }
}

impl std::error::Error for S2Error {}
impl std::error::Error for RecordFault {}

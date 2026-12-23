//! MXFP4-S2 (ADR-013 §4): the exponents of an `MXFP4` expert as a per-row base and 2-bit deltas.
//!
//! The checkpoint's routed experts are MXFP4: E2M1 codes with one E8M0 exponent per 32 columns,
//! 196,608 exponent bytes per expert. Rows rarely span more than four binades, so a row's exponents
//! fit in its minimum plus 2 bits per block — 58,112 bytes per expert, 3.38× fewer — and a row that
//! does not fit keeps reading its original exponents. Every weight is multiplied by the same
//! exponent byte either way: decoded weights are bit-identical, the KL divergence is 0 by
//! construction, nothing is requantized and no file besides the `.splug` is needed.
//!
//! - [`scales`]: the W1 and W2 row packings, bit for bit those of spark.cu v7.
//! - [`record`]: the `MXFP4_S2` record (format 22), its descriptor, transcoding from and to `MXFP4`.
//! - [`tensor`]: a tensor of format 22 for a loader, which gets no record that has not been checked.
//! - [`error`]: what is wrong with one that is refused, and where.
//! - [`budget`]: what the smaller exponent planes save per decode step `[ROOFLINE]`.
pub mod budget;
pub mod error;
pub mod record;
pub mod scales;
pub mod tensor;

pub use error::{RecordFault, S2Error};
pub use record::{expert_decode, to_mxfp4, transcode, validate_desc, verify_record, Layout, PackStats, FORMAT_ID};
pub use tensor::S2Tensor;

//! A tensor of format 22 as a loader takes it from a file: nothing in it is believed before it has been checked.
//!
//! No kernel checks what an S2 region says (ADR-013 §8.5). A damaged one is no error on the device but other weights,
//! and not the same ones in every kernel: where a base and a delta add up to 256, one of K08's has a scale of −0, and
//! the other, in W1, a carry into the exponent of another block.
//!
//! So [`S2Tensor::open`] holds the descriptor to the one that its shape implies, and [`S2Tensor::record`] a record to
//! its own exponents before it hands it out. Of the codes a record has no second copy: only the tensor's checksum shows
//! damage to those, and nothing here reads that. An exponent of 255 is not damage. It is the NaN of E8M0 and comes back
//! as one; what refuses it is `sparkplug_format::finite`.
use sparkplug_core::weights::{TensorDesc, TensorFormat};

use crate::error::S2Error;
use crate::record::{check_desc, check_record, expert_decode, Layout, PackStats};

/// A tensor whose descriptor and size have been checked. A record is checked when it is read.
#[derive(Debug, Clone, Copy)]
pub struct S2Tensor<'a> {
    layout: Layout,
    bytes: &'a [u8],
}

impl<'a> S2Tensor<'a> {
    /// Checks `desc`, and that `bytes` are as many as it says. Reads no record: that is [`Self::verify`].
    pub fn open(desc: &TensorDesc, bytes: &'a [u8]) -> Result<S2Tensor<'a>, S2Error> {
        let layout = check_desc(desc, TensorFormat::Mxfp4S2)?;
        if bytes.len() as u64 != desc.bytes {
            return Err(S2Error::Size { got: bytes.len() as u64, want: desc.bytes });
        }
        Ok(S2Tensor { layout, bytes })
    }

    /// The layout that all records have.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Records of the tensor.
    pub fn experts(&self) -> usize {
        self.bytes.len() / self.layout.record_bytes as usize
    }

    /// The record of expert `e`, after checking it, and what packing found in it.
    ///
    /// # Panics
    /// If the tensor has no expert `e`.
    pub fn record(&self, e: usize) -> Result<(&'a [u8], PackStats), S2Error> {
        assert!(e < self.experts(), "expert {e} of {}", self.experts());
        let size = self.layout.record_bytes as usize;
        let record = &self.bytes[e * size..][..size];
        match check_record(&self.layout, record) {
            Ok(stats) => Ok((record, stats)),
            Err(fault) => Err(S2Error::Record { expert: e, fault }),
        }
    }

    /// `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])` of expert `e` in FP32, decoded through its S2 region after checking it.
    ///
    /// # Panics
    /// If the tensor has no expert `e`.
    pub fn expert(&self, e: usize) -> Result<(Vec<f32>, Vec<f32>), S2Error> {
        Ok(expert_decode(&self.layout, self.record(e)?.0))
    }

    /// Checks every record; the error is that of the first damaged one.
    pub fn verify(&self) -> Result<PackStats, S2Error> {
        let mut all = PackStats::default();
        for e in 0..self.experts() {
            all.add(self.record(e)?.1);
        }
        Ok(all)
    }
}

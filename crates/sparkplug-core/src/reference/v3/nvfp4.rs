//! The records K18 `experts` reads: an expert in the codes it was released with, FP8 or NVFP4, or in
//! BF16 where the release left it alone, as NVIDIA's does the draft layer's.
use crate::layouts::{fp8_expert_decode, ExpertGeom};
use crate::numerics::bf16_slice_to_f32;
use crate::weights::TensorFormat;

/// `(W1 [2 · n_mid, k_lat], W2 [k_lat, n_mid])` of a record: the rows of the gate, then those of the up
/// projection; and the way back.
pub type Decode = fn(ExpertGeom, &[u8]) -> (Vec<f32>, Vec<f32>);

/// The size of an expert's record in a format, and what its bytes say. `None`: no expert has it.
pub fn record(format: u32, g: ExpertGeom) -> Option<(u64, Decode)> {
    // A shape from a file: every size below is less than 8 · n · k, which 64 bits have to count.
    (g.n_mid as u64).checked_mul(g.k_lat as u64).filter(|&nk| nk <= u64::MAX / 8)?;
    let in_groups = [g.n_mid, g.k_lat].iter().all(|side| side % ExpertGeom::NVFP4_GROUP == 0);
    match TensorFormat::from_u16(u16::try_from(format).ok()?)? {
        TensorFormat::Fp8B128 => Some((g.fp8_sub_offsets().1, |g, b| fp8_expert_decode(b, g))),
        TensorFormat::Nvfp4 if in_groups => Some((g.nvfp4_sub_offsets().1, |g, b| g.nvfp4_expert_decode(b))),
        // One matrix after the other, both row by row.
        TensorFormat::RawBf16 => Some((6 * (g.n_mid * g.k_lat) as u64, |g, b| {
            let mut w = bf16_slice_to_f32(b);
            let w2 = w.split_off(2 * g.n_mid * g.k_lat);
            (w, w2)
        })),
        _ => None,
    }
}

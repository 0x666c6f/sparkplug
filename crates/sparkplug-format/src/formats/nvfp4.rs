//! `NVFP4`: experts in the codes of an NVFP4 release, unchanged ([`ExpertGeom::nvfp4_expert_decode`]
//! has what they mean).
use sparkplug_core::layouts::{up, ExpertGeom};
use sparkplug_core::numerics::f32_slice;

use crate::header::ALIGN_TENSOR;
use crate::FormatError;

/// Bytes from one expert's record to the next: whole pages.
pub fn stride(g: ExpertGeom) -> u64 {
    up(g.nvfp4_sub_offsets().1, ALIGN_TENSOR)
}

/// The record of one expert, `stride` bytes, from the tensors `read` gives for `gate_proj.weight`,
/// `gate_proj.weight_scale`, `gate_proj.weight_scale_2`, `gate_proj.input_scale` and so on. The scale
/// of the activations goes in as it is, for whoever may quantize them one day.
pub fn assemble(g: ExpertGeom, mut read: impl FnMut(&str) -> Result<Vec<u8>, FormatError>) -> Result<Vec<u8>, FormatError> {
    let ([w1, s1, w2, s2], size) = g.nvfp4_sub_offsets();
    let elements = (g.n_mid * g.k_lat) as u64;
    let (codes, scales) = (elements / 2, elements / ExpertGeom::NVFP4_GROUP as u64);
    let mut record = vec![0u8; stride(g) as usize];
    for (i, (part, weight, scale)) in [("gate_proj", w1, s1), ("up_proj", w1 + codes, s1 + scales), ("down_proj", w2, s2)].into_iter().enumerate() {
        let scalar = size - ExpertGeom::NVFP4_SCALARS + 4 * i as u64;
        for (tensor, at, want) in [("weight", weight, codes), ("weight_scale", scale, scales), ("weight_scale_2", scalar, 4), ("input_scale", scalar + 12, 4)] {
            let name = format!("{part}.{tensor}");
            let b = read(&name)?;
            if b.len() as u64 != want {
                return Err(FormatError::Inventory(format!("{name}: {} bytes, expected {want}", b.len())));
            }
            if want == 4 {
                positive(&name, f32_slice(&b)[0])?;
            }
            record[at as usize..][..b.len()].copy_from_slice(&b);
        }
    }
    Ok(record)
}

/// A scale of a whole matrix, if it is one: neither zero, which leaves nothing of the matrix, nor
/// negative, nor so large that the largest code overflows.
pub fn positive(name: &str, scale: f32) -> Result<f32, FormatError> {
    match scale > 0.0 && (scale * 448.0 * 6.0).is_finite() {
        true => Ok(scale),
        false => Err(FormatError::Inventory(format!("{name} is {scale}: a scale is a positive number"))),
    }
}

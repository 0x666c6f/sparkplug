//! `FP8B128` and `RAW_E4M3` (§6.9): weights in the E4M3 codes they were released with, unchanged.
use sparkplug_core::layouts::{up, ExpertGeom};

use super::{not_finite, raw};
use crate::header::ALIGN_TENSOR;
use crate::FormatError;

/// The first code that is not a number. E4M3 has one NaN per sign and no infinities.
pub fn first_nan(codes: &[u8]) -> Option<usize> {
    const BLOCK: usize = 4096;
    let nan = |c: &u8| c & 0x7F == 0x7F;
    let block = codes.chunks(BLOCK).position(|b| b.iter().fold(false, |any, c| any | nan(c)))? * BLOCK;
    codes[block..].iter().position(nan).map(|i| block + i)
}

/// Bytes from one expert's record to the next: whole pages.
pub fn stride(g: ExpertGeom) -> u64 {
    up(g.fp8_sub_offsets().1, ALIGN_TENSOR)
}

/// The record of one expert, `stride` bytes, from the tensors `read` gives for `gate_proj.weight`,
/// `gate_proj.weight_scale_inv` and so on.
pub fn assemble(g: ExpertGeom, mut read: impl FnMut(&str) -> Result<Vec<u8>, FormatError>) -> Result<Vec<u8>, FormatError> {
    let (so, size) = g.fp8_sub_offsets();
    let (codes, scales) = ((g.n_mid * g.k_lat) as u64, size - so[3]);
    let mut record = vec![0u8; stride(g) as usize];
    for (part, at, scales_at) in [("gate_proj", so[0], so[1]), ("up_proj", so[0] + codes, so[1] + scales), ("down_proj", so[2], so[3])] {
        for (name, at, want) in [(format!("{part}.weight"), at, codes), (format!("{part}.weight_scale_inv"), scales_at, scales)] {
            let b = read(&name)?;
            if b.len() as u64 != want {
                return Err(FormatError::Inventory(format!("{name}: {} bytes, expected {want}", b.len())));
            }
            record[at as usize..][..b.len()].copy_from_slice(&b);
        }
    }
    Ok(record)
}

/// The first code or scale that is not finite in `b`, the bytes from `at` on of the records of tensor
/// `name`: `blk.3.moe.experts[5].W1[3, 17] is NaN: a weight must be finite`. A scale is four bytes at a
/// multiple of four, and so must `at` be.
pub fn first_not_finite(name: &str, g: ExpertGeom, stride: u64, at: u64, b: &[u8]) -> Option<String> {
    let (so, size) = g.fp8_sub_offsets();
    let (n, k, scales) = (g.n_mid as u64, g.k_lat as u64, size - so[3]);
    let planes = [("W1", so[0], 2 * n * k, k), ("S1", so[1], 2 * scales, 0), ("W2", so[2], k * n, n), ("S2", so[3], scales, 0)];
    (at / stride..(at + b.len() as u64).div_ceil(stride)).find_map(|e| {
        planes.iter().find_map(|&(plane, from, len, width)| {
            let start = (e * stride + from).max(at);
            let end = (e * stride + from + len).min(at + b.len() as u64);
            let part = b.get((start - at) as usize..end.checked_sub(at)? as usize)?;
            let before = (start - e * stride - from) as usize;
            let name = format!("{name}[{e}].{plane}");
            match width {
                0 => raw::first_non_finite(part, 4).map(|(i, v)| not_finite(&name, &[len / 4], before / 4 + i, v)),
                _ => first_nan(part).map(|i| not_finite(&name, &[len / width, width], before + i, f32::NAN)),
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::fp8_expert_decode;
    use sparkplug_core::numerics::f32_bytes;

    /// 140 × 160: two blocks down and two across, neither side whole.
    const G: ExpertGeom = ExpertGeom { n_mid: 140, k_lat: 160 };

    fn parts(name: &str) -> Vec<u8> {
        let first = ["gate_proj", "up_proj", "down_proj"].iter().position(|p| name.starts_with(p)).unwrap() as u8;
        match name.ends_with("_scale_inv") {
            // 1, 2, 3, 4 for the gate, 5 to 8 for the up projection, 9 to 12 for the down projection.
            true => f32_bytes(&[1.0, 2.0, 3.0, 4.0].map(|s| s + 4.0 * first as f32)),
            // Codes of 1, 1.125 and 1.25.
            false => vec![0x38 + first; 140 * 160],
        }
    }

    #[test]
    fn an_assembled_record_decodes_to_the_codes_and_scales_of_its_tensors() {
        let record = assemble(G, |n| Ok(parts(n))).unwrap();
        assert_eq!((record.len() as u64, stride(G)), (stride(G), 69_632));
        let (w1, w2) = fp8_expert_decode(&record, G);
        let (gate, up) = w1.split_at(140 * 160);
        assert_eq!([gate[0], gate[128], gate[128 * 160], gate[139 * 160 + 159]], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!([up[0], up[128], up[128 * 160], up[139 * 160 + 159]], [5.0, 6.0, 7.0, 8.0].map(|s| 1.125 * s));
        assert_eq!([w2[0], w2[128], w2[128 * 140], w2[159 * 140 + 139]], [9.0, 10.0, 11.0, 12.0].map(|s| 1.25 * s));
        let short = assemble(G, |n| Ok(parts(n)[1..].to_vec())).unwrap_err().to_string();
        assert!(short.contains("gate_proj.weight: 22399 bytes, expected 22400"), "{short}");
        // The released model's (ADR-014 §4.4).
        assert_eq!(stride(ExpertGeom { n_mid: 512, k_lat: 2048 }), 3_149_824);
    }

    #[test]
    fn a_nan_is_found_in_any_plane_of_any_record_however_the_bytes_arrive() {
        let one = assemble(G, |n| Ok(parts(n))).unwrap();
        let (so, stride) = (G.fp8_sub_offsets().0.map(|o| o as usize), one.len());
        let whole = [one.clone(), one.clone(), one].concat();
        for (at, bytes, want) in [
            (0, vec![0x7F], "x[0].W1[0, 0] is NaN"),
            (stride + 139 * 160 + 7, vec![0xFF], "x[1].W1[139, 7] is NaN"),
            (2 * stride + 279 * 160 + 159, vec![0x7F], "x[2].W1[279, 159] is NaN"),
            (stride + so[1] + 4 * 5, f32::INFINITY.to_le_bytes().to_vec(), "x[1].S1[5] is inf"),
            (stride + so[2] + 140 * 3 + 1, vec![0x7F], "x[1].W2[3, 1] is NaN"),
            (2 * stride + so[3] + 4 * 3, f32::NAN.to_le_bytes().to_vec(), "x[2].S2[3] is NaN"),
        ] {
            let mut b = whole.clone();
            b[at..at + bytes.len()].copy_from_slice(&bytes);
            for chunk in [b.len(), stride, 4096, 20_000] {
                let found = b.chunks(chunk).enumerate().find_map(|(i, c)| first_not_finite("x", G, stride as u64, (i * chunk) as u64, c)).unwrap();
                assert!(found.starts_with(want), "in chunks of {chunk}: {found}");
            }
        }
        assert_eq!(first_not_finite("x", G, stride as u64, 0, &whole), None);
        // Padding is not a weight.
        let mut b = whole;
        b[stride - 1] = 0x7F;
        assert_eq!(first_not_finite("x", G, stride as u64, 0, &b), None);
    }

    #[test]
    fn codes_that_are_not_numbers() {
        assert_eq!(first_nan(&[0x7E, 0xFE, 0x00, 0x80]), None);
        for i in [0, 4_095, 4_096, 9_999] {
            let mut b = vec![0x7E; 10_000];
            b[i] = 0xFF;
            assert_eq!(first_nan(&b), Some(i));
        }
    }
}

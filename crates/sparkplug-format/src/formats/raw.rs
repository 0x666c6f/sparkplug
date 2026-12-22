//! `RAW_*` (§6.1): row-major, native element type, no padding between rows.
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16, round_bf16};

use crate::FormatError;

/// The first value of little-endian floats — BF16 if `width` is 2, F32 if 4 — that is NaN or
/// infinite, and its index.
pub fn first_non_finite(bytes: &[u8], width: usize) -> Option<(usize, f32)> {
    const BLOCK: usize = 1 << 16;
    bytes.chunks(BLOCK).enumerate().find_map(|(b, chunk)| {
        let v = if width == 2 { bf16_slice_to_f32(chunk) } else { f32_slice(chunk) };
        super::first_non_finite(&v).map(|i| (b * BLOCK / width + i, v[i]))
    })
}

/// Encodes `values` as BF16 (`RAW_BF16` tensors computed by the converter), and says how far from
/// them the worst one ends up.
pub fn rounded_bf16(values: impl Iterator<Item = f64>) -> (Vec<u8>, f32) {
    let (mut out, mut err) = (Vec::new(), 0f64);
    for v in values {
        out.extend(f32_to_bf16(v as f32).to_le_bytes());
        err = err.max((round_bf16(v as f32) as f64 - v).abs());
    }
    (out, err as f32)
}

/// Encodes u32 values little-endian (the shortlist).
pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Encodes f32 values little-endian (`RAW_F32` tensors computed by the converter).
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Checks a shortlist: strictly increasing, below `vocab`, length a positive multiple of 256 (§6.8).
pub fn check_shortlist(ids: &[u32], vocab: u32) -> Result<(), FormatError> {
    if ids.is_empty() || ids.len() % 256 != 0 {
        return Err(FormatError::Inventory(format!("shortlist length {} is not a positive multiple of 256", ids.len())));
    }
    if let Some(w) = ids.windows(2).find(|w| w[0] >= w[1]) {
        return Err(FormatError::Inventory(format!("shortlist is not strictly increasing at {} → {}", w[0], w[1])));
    }
    if *ids.last().unwrap() >= vocab {
        return Err(FormatError::Inventory(format!("shortlist id {} ≥ vocab {vocab}", ids.last().unwrap())));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortlist_rules() {
        let ok: Vec<u32> = (0..256).map(|i| i * 2).collect();
        assert!(check_shortlist(&ok, 512).is_ok());
        assert!(check_shortlist(&ok[..255], 512).is_err());
        let mut dup = ok.clone();
        dup[10] = dup[9];
        assert!(check_shortlist(&dup, 512).is_err());
        assert!(check_shortlist(&ok, 510).is_err());
        assert_eq!(u32_bytes(&[0x0102_0304]), vec![4, 3, 2, 1]);
    }

    #[test]
    fn the_first_value_that_is_not_finite_is_found_wherever_it_is() {
        let n = 100_000;
        let bf16 = |i: usize, bits: u16| {
            let mut b = vec![0u8; 2 * n];
            b[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            b
        };
        for i in [0, 4_095, 4_096, 32_767, 32_768, n - 1] {
            assert_eq!(first_non_finite(&bf16(i, 0x7F80), 2), Some((i, f32::INFINITY)));
            assert!(first_non_finite(&bf16(i, 0xFFC1), 2).is_some_and(|(j, v)| j == i && v.is_nan()));
            assert_eq!(first_non_finite(&bf16(i, 0x7F7F), 2), None, "the largest finite BF16");
            let mut v = vec![0f32; n];
            v[i] = f32::NEG_INFINITY;
            assert_eq!(first_non_finite(&f32_bytes(&v), 4), Some((i, f32::NEG_INFINITY)));
        }
        assert_eq!(super::super::not_finite("w", &[4, 5, 6], 2 * 30 + 3 * 6 + 1, f32::NAN), "w[2, 3, 1] is NaN: a weight must be finite");
    }
}

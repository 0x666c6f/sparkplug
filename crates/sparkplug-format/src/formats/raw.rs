//! `RAW_*` (§6.1): row-major, native element type, no padding between rows.
use crate::FormatError;

/// Concatenates source tensors verbatim (the §4.1 stacking of small parameters).
pub fn concat(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for p in parts {
        out.extend_from_slice(p);
    }
    out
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
}

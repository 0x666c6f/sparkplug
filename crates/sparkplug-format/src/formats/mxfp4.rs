//! `MXFP4` (§6.6): the checkpoint's packed expert tensors, concatenated per expert, unchanged.
use sparkplug_core::layouts::ExpertGeom;

use crate::FormatError;

/// Assembles one expert record `[W1 codes | S1 | W2 codes | S2]` from the four checkpoint tensors.
pub fn assemble(g: ExpertGeom, w1: &[u8], s1: &[u8], w2: &[u8], s2: &[u8], out: &mut Vec<u8>) -> Result<(), FormatError> {
    let (so, size) = g.mxfp4_sub_offsets();
    let want = [so[1] - so[0], so[2] - so[1], so[3] - so[2], size - so[3]];
    for (i, (part, w)) in [w1, s1, w2, s2].iter().zip(want).enumerate() {
        if part.len() as u64 != w {
            return Err(FormatError::Inventory(format!("MXFP4 expert plane {i}: {} bytes, expected {w}", part.len())));
        }
        out.extend_from_slice(part);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::mxfp4_expert_decode;

    #[test]
    fn real_record_geometry() {
        let (so, size) = ExpertGeom { n_mid: 4096, k_lat: 768 }.mxfp4_sub_offsets();
        assert_eq!(so, [0, 1_572_864, 1_671_168, 3_244_032]);
        assert_eq!(size, 3_342_336);
    }

    #[test]
    fn assembled_record_decodes_to_the_checkpoint_values() {
        let g = ExpertGeom { n_mid: 64, k_lat: 32 };
        // W1 [64, 32]: every byte 0x21 → elements (1 → 0.5, 2 → 1.0); scales 128 → ×2.
        let w1 = vec![0x21u8; 64 * 16];
        let s1 = vec![128u8; 64];
        // W2 [32, 64]: 0x9F → (15 → −6, 9 → −0.5); scale 127 → ×1.
        let w2 = vec![0x9Fu8; 32 * 32];
        let s2 = vec![127u8; 32 * 2];
        let mut rec = Vec::new();
        assemble(g, &w1, &s1, &w2, &s2, &mut rec).unwrap();
        let (a, b) = mxfp4_expert_decode(&rec, g);
        assert_eq!(&a[..2], &[1.0, 2.0]);
        assert_eq!(&b[..2], &[-6.0, -0.5]);
        assert!(assemble(g, &w1[1..], &s1, &w2, &s2, &mut Vec::new()).is_err());
    }
}

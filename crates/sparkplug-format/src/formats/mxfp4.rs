//! `MXFP4` (§6.6): the checkpoint's packed expert tensors, concatenated per expert, unchanged.
use sparkplug_core::layouts::ExpertGeom;

use crate::FormatError;

/// The four checkpoint tensors of an expert, in the order of its record.
const PARTS: [&str; 4] = ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"];

/// Assembles one expert record `[W1 codes | S1 | W2 codes | S2]` from the four checkpoint tensors.
/// Every E2M1 code is a number; of the UE8M0 scales 0xFF is not, and is refused.
pub fn assemble(g: ExpertGeom, w1: &[u8], s1: &[u8], w2: &[u8], s2: &[u8], out: &mut Vec<u8>) -> Result<(), FormatError> {
    let (so, size) = g.mxfp4_sub_offsets();
    let want = [so[1] - so[0], so[2] - so[1], so[3] - so[2], size - so[3]];
    for (i, (part, w)) in [w1, s1, w2, s2].iter().zip(want).enumerate() {
        if part.len() as u64 != w {
            return Err(FormatError::Inventory(format!("{}: {} bytes, expected {w}", PARTS[i], part.len())));
        }
        if i % 2 == 1 {
            if let Some(at) = part.iter().position(|&s| s == 0xFF) {
                return Err(FormatError::Inventory(super::not_finite(PARTS[i], &[w], at, f32::NAN)));
            }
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
        // 0xFF is two codes in a weight, and not a number in a scale.
        assert!(assemble(g, &vec![0xFF; w1.len()], &s1, &w2, &s2, &mut Vec::new()).is_ok());
        let mut nan = s2.clone();
        nan[9] = 0xFF;
        let e = assemble(g, &w1, &s1, &w2, &nan, &mut Vec::new()).unwrap_err().to_string();
        assert!(e.contains("w2.weight_scale[9] is NaN"), "{e}");
    }
}

//! Procedural codebooks: the value of a trellis state is computed from the state, so the decoder
//! streams no table (QTIP §3.2, arXiv 2406.11235v4).
use sparkplug_core::numerics::f16_to_f32;

/// FP16 bit pattern of 0.922, the `m` constant of the 3INST code.
const INST3_M: u32 = 0x3B60;

/// A code that maps an `L`-bit trellis state to one weight value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codebook {
    /// QTIP "3INST": one multiply-add, one mask-and-xor, then the sum of the two FP16 halves.
    Inst3,
    /// QTIP "1MAD": one multiply-add, then the centred sum of the four bytes.
    Mad1,
}

impl Codebook {
    /// The id of the code in the directory of a tensor ([`crate::tensor`]).
    pub const fn id(self) -> u8 {
        match self {
            Codebook::Inst3 => 1,
            Codebook::Mad1 => 2,
        }
    }

    /// The code of an id. 0 is the id of none, so that zeroed bytes describe no record.
    pub fn from_id(id: u8) -> Option<Self> {
        [Codebook::Inst3, Codebook::Mad1].into_iter().find(|c| c.id() == id)
    }

    /// The raw value of `state`. The decoder multiplies it by the stored scales and by nothing else.
    #[inline]
    pub fn raw(self, state: u32) -> f32 {
        match self {
            Codebook::Inst3 => {
                let x = state.wrapping_mul(89_226_354).wrapping_add(64_248_484);
                let y = (x & 0x8FFF_8FFF) ^ ((INST3_M << 16) | INST3_M);
                f16_to_f32(y as u16) + f16_to_f32((y >> 16) as u16)
            }
            Codebook::Mad1 => {
                let x = state.wrapping_mul(34_038_481).wrapping_add(76_625_530);
                let sum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
                (sum as f32 - 510.0) / 147.8
            }
        }
    }

    /// The raw values of all `2^l_bits` states and their root mean square.
    pub fn table(self, l_bits: u32) -> CodeTable {
        let raw: Vec<f32> = (0..1u32 << l_bits).map(|s| self.raw(s)).collect();
        let energy: f64 = raw.iter().map(|&v| v as f64 * v as f64).sum();
        let mean: f64 = raw.iter().map(|&v| v as f64).sum::<f64>() / raw.len() as f64;
        let rms = (energy / raw.len() as f64).sqrt();
        CodeTable { raw, rms: rms as f32, mean: mean as f32 }
    }
}

/// The values of every state of one code at one state width.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeTable {
    /// `raw[state]`, as the decoder computes it.
    pub raw: Vec<f32>,
    /// Root mean square over the states: the encoder folds it into the stored scale.
    pub rms: f32,
    /// Mean over the states (≈ 0).
    pub mean: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::numerics::round_f16;

    #[test]
    fn ids_name_one_code_each() {
        assert_eq!((Codebook::from_id(1), Codebook::from_id(2)), (Some(Codebook::Inst3), Some(Codebook::Mad1)));
        assert!((0..=255).filter_map(Codebook::from_id).all(|c| Codebook::from_id(c.id()) == Some(c)));
        assert_eq!((0..=255).filter_map(Codebook::from_id).count(), 2);
    }

    /// The A operand of a tensor-core MMA is FP16, the sum of the two halves is not always.
    #[test]
    fn rounding_a_value_to_fp16_is_far_below_the_error_of_the_code() {
        let raw = Codebook::Inst3.table(16).raw;
        let rounded: Vec<f32> = raw.iter().map(|&v| round_f16(v)).collect();
        let inexact = raw.iter().zip(&rounded).filter(|(a, b)| a != b).count() as f64 / raw.len() as f64;
        assert!((inexact - 0.423).abs() < 5e-4, "{inexact} of the values are not FP16 numbers");
        let noise = crate::metrics::sqnr_db(&raw, &rounded);
        assert!((noise - 72.8).abs() < 0.05, "rounding them is noise at {noise} dB; the code itself has 23.3 dB at 4.0 bits");
    }

    #[test]
    fn inst3_halves_are_bounded_fp16_values() {
        // Sign free, exponent in 12..=15, mantissa free: each half is in ±[0.125, 2).
        for s in 0..1u32 << 16 {
            let v = Codebook::Inst3.raw(s);
            assert!(v.is_finite() && v.abs() < 4.0, "state {s} gives {v}");
        }
    }

    #[test]
    fn tables_are_centred_and_have_the_expected_spread() {
        let t = Codebook::Inst3.table(16);
        assert_eq!(t.raw.len(), 65_536);
        assert!(t.mean.abs() < 0.02, "3INST mean {}", t.mean);
        // Two independent halves of variance 0.7747 each: rms ≈ 1.245.
        assert!((t.rms - 1.245).abs() < 0.02, "3INST rms {}", t.rms);
        let m = Codebook::Mad1.table(16);
        assert!(m.mean.abs() < 0.02, "1MAD mean {}", m.mean);
        assert!((m.rms - 1.0).abs() < 0.02, "1MAD rms {}", m.rms);
    }

    #[test]
    fn the_codes_are_pinned() {
        // Golden values: a decoder that disagrees here decodes every artifact wrongly.
        // State 0 by hand: x = 0x03D4_5AA4, masked and xored to 0x38B4 and 0x31C4, 0.587890625 + 0.18017578125.
        assert_eq!(Codebook::Inst3.raw(0), 0.768_066_4);
        let bits: Vec<u32> = [0u32, 1, 2, 0xFFFF].iter().map(|&s| Codebook::Inst3.raw(s).to_bits()).collect();
        assert_eq!(bits, [0x3F44_A000, 0xBF6B_5800, 0x3F6E_7000, 0xBE22_0000]);
        // State 0 of 1MAD is the constant itself: the sum of its four bytes is 325.
        let sum: u32 = 76_625_530u32.to_le_bytes().iter().map(|&b| b as u32).sum();
        assert_eq!(sum, 325);
        assert_eq!(Codebook::Mad1.raw(0), (325.0 - 510.0) / 147.8);
    }
}

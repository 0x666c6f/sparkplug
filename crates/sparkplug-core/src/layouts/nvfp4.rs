//! `NVFP4`: a SwiGLU expert in the codes of an NVFP4 release, unchanged.
//!
//! ```text
//! w[r, c] = E2M1(code[r, c]) · (E4M3(scale[r, c / 16]) · scale_2)
//! ```
//!
//! in FP32, the product in parentheses rounded first. So ModelOpt, which writes these releases, reads
//! them back (`NVFP4QTensor.dequantize`), and so does vLLM. Two codes share a byte, the even column in
//! its low half. `scale_2` is one number for the matrix. Without it a weight has six significant bits
//! at most, so a kernel can hold `E2M1 · E4M3` in FP16 and multiply `scale_2` into a row's sum.
//!
//! A release gives each matrix an `input_scale` as well, the FP32 scale its activations are quantized
//! to NVFP4 with. The record keeps the number and nothing reads it: activations stay as they are.
use crate::layouts::{up, ExpertGeom, ALIGN_TILE};
use crate::numerics::{e2m1_to_f32, e4m3_to_f32, f32_slice};

impl ExpertGeom {
    /// Columns of a row that share an E4M3 scale in an `NVFP4` record.
    pub const NVFP4_GROUP: usize = 16;
    /// The last bytes of an `NVFP4` record, six FP32: `scale_2` of the gate, of the up and of the down
    /// projection, then the `input_scale` of each.
    pub const NVFP4_SCALARS: u64 = 24;

    /// `[W1 codes | S1 | W2 codes | S2]` offsets and record size for `NVFP4`; the scalars are the
    /// record's end. `W1` is the gate, then the up projection, and so is `S1`. Every plane starts at a
    /// multiple of 128 bytes, and so do the scalars.
    pub fn nvfp4_sub_offsets(&self) -> ([u64; 4], u64) {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let (codes, scales) = (n * k / 2, n * k / Self::NVFP4_GROUP as u64);
        let s1 = up(2 * codes, ALIGN_TILE);
        let w2 = up(s1 + 2 * scales, ALIGN_TILE);
        let s2 = up(w2 + codes, ALIGN_TILE);
        ([0, s1, w2, s2], up(s2 + scales, ALIGN_TILE) + Self::NVFP4_SCALARS)
    }

    /// The weights of one matrix, row after row, from its codes, its scales and its `scale_2`.
    pub fn nvfp4_matrix_decode(codes: &[u8], scales: &[u8], scale_2: f32) -> Vec<f32> {
        assert_eq!(codes.len(), scales.len() * Self::NVFP4_GROUP / 2, "a scale for every {} codes", Self::NVFP4_GROUP);
        let mut out = Vec::with_capacity(2 * codes.len());
        for (codes, &scale) in codes.chunks_exact(Self::NVFP4_GROUP / 2).zip(scales) {
            let scale = e4m3_to_f32(scale) * scale_2;
            out.extend(codes.iter().flat_map(|c| [c & 0xF, c >> 4]).map(|c| e2m1_to_f32(c) * scale));
        }
        out
    }

    /// Decodes one `NVFP4` record into `(W1 [2 · n_mid, k_lat], W2 [k_lat, n_mid])`.
    pub fn nvfp4_expert_decode(&self, record: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let (so, size) = self.nvfp4_sub_offsets();
        let ([w1, s1, w2, s2], size) = (so.map(|v| v as usize), size as usize);
        let (codes, scales) = (self.n_mid * self.k_lat / 2, self.n_mid * self.k_lat / Self::NVFP4_GROUP);
        let scale_2 = f32_slice(&record[size - Self::NVFP4_SCALARS as usize..][..12]);
        let matrix = |w: usize, s: usize, i: usize| Self::nvfp4_matrix_decode(&record[w..][..codes], &record[s..][..scales], scale_2[i]);
        ([matrix(w1, s1, 0), matrix(w1 + codes, s1 + scales, 1)].concat(), matrix(w2, s2, 2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::f32_bytes;

    #[test]
    fn the_released_experts_record() {
        let g = ExpertGeom { n_mid: 512, k_lat: 2048 };
        let (so, size) = g.nvfp4_sub_offsets();
        assert_eq!((so, size), ([0, 1_048_576, 1_179_648, 1_703_936], 1_769_472 + 24));
        // A row of W1 is eight lines of codes and one of scales; one of W2, two and a quarter.
        assert_eq!([2048 / 2, 2048 / 16, 512 / 2, 512 / 16], [8 * 128, 128, 2 * 128, 32]);
        // Planes that do not fill their last line: 16 rows of 9 scales are 144 bytes.
        let (so, size) = ExpertGeom { n_mid: 16, k_lat: 144 }.nvfp4_sub_offsets();
        assert_eq!((so, size), ([0, 2_304, 2_688, 3_840], 4_096 + 24));
    }

    #[test]
    fn a_weight_by_hand() {
        // Of the first byte the low half is the first column: 0.5, then 1. Then 6 and −6, −0.5 and 0.
        let mut codes = [0u8; 16];
        codes[..3].copy_from_slice(&[0x21, 0xF7, 0x09]);
        codes[8] = 0x52;
        // 1.5 for the first 16 columns, 2 for the others, and 0.25 for all.
        let w = ExpertGeom::nvfp4_matrix_decode(&codes, &[0x3C, 0x40], 0.25);
        assert_eq!((w.len(), &w[..7]), (32, &[0.1875, 0.375, 2.25, -2.25, -0.1875, 0.0, 0.0][..]));
        assert_eq!(w[16..18], [0.5, 1.5]);
    }

    /// 1.125 · (1 + 5 · 2⁻²³) is no FP32 number. Rounded before 3 multiplies it, the weight is another one
    /// than rounded after.
    #[test]
    fn the_scales_are_multiplied_first() {
        let scale_2 = f32::from_bits(1f32.to_bits() + 5);
        let w = ExpertGeom::nvfp4_matrix_decode(&[0x55; 8], &[0x39], scale_2)[0];
        assert_eq!(w, 3.0 * (1.125 * scale_2));
        let once = (3.0 * 1.125 * scale_2 as f64) as f32;
        assert_eq!(w.to_bits().abs_diff(once.to_bits()), 1, "this scale does not tell the two orders apart");
    }

    #[test]
    fn a_record_has_a_scale_for_each_matrix() {
        let g = ExpertGeom { n_mid: 16, k_lat: 32 };
        let ([w1, s1, w2, s2], size) = g.nvfp4_sub_offsets();
        let mut record = vec![0xEE; size as usize];
        let mut put = |at: u64, bytes: &[u8]| record[at as usize..][..bytes.len()].copy_from_slice(bytes);
        // Codes of 1, 2 and 4 with scales of 1, 2 and 4, times 1, 10 and 100.
        for (i, [codes, scales]) in [[w1, s1], [w1 + 256, s1 + 32], [w2, s2]].into_iter().enumerate() {
            put(codes, &[[0x22, 0x44, 0x66][i]; 256]);
            put(scales, &[[0x38, 0x40, 0x48][i]; 32]);
        }
        put(size - 24, &f32_bytes(&[1.0, 10.0, 100.0, 7.0, 8.0, 9.0]));
        let (up, down) = g.nvfp4_expert_decode(&record);
        assert_eq!(up, [vec![1.0; 512], vec![40.0; 512]].concat());
        assert_eq!(down, [1600.0; 512]);
    }
}

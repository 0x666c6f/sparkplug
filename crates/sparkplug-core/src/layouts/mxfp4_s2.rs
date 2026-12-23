//! `MXFP4_S2`: an `MXFP4` expert, and behind it the exponents of its rows once more, packed (ADR-013 §4).
//!
//! ```text
//! W1, a row:  8 bytes, little endian   min | Σ (e[b] − min) << (8 + 2b)               b < k_lat / 32
//! W2, a row:  1 byte                   min
//!             32 bytes                 byte l = Σ (e[l + 32i] − min) << 2i            i < 4
//! ```
//!
//! for a row whose exponents `e` lie within 3 of the least of them. Any other row is a *far* one: bit 56 of
//! its word is set, or its first byte is 255, and it has its exponents only where `MXFP4` has them. W1 has the
//! form for up to 24 blocks of 32 columns, W2 for 128 exactly; with another number every row is far.
//!
//! So a kernel reads both planes of codes and, in place of the exponents, the packed ones and the far rows'.
//! The crate `sparkplug-mxfp4s2` writes these records and checks them. What is here is what K08 has to compute.
use crate::layouts::{mxfp4_matrix_decode, up, ExpertGeom};

/// Where an `MXFP4_S2` record has what `MXFP4` does not, in bytes from its first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp4S2Offsets {
    /// A word for each row of W1. The `MXFP4` record ends here, and this is the descriptor's `aux`.
    pub words: u64,
    /// The least exponent of each row of W2.
    pub bases: u64,
    /// 32 bytes for each row of W2.
    pub deltas: u64,
    /// Zeros from here on.
    pub end: u64,
    /// The size of the record, a whole number of pages.
    pub record: u64,
}

impl ExpertGeom {
    pub fn mxfp4_s2_offsets(&self) -> Mxfp4S2Offsets {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let words = self.mxfp4_sub_offsets().1;
        let bases = words + 8 * n;
        let deltas = bases + k;
        let end = deltas + 32 * k;
        Mxfp4S2Offsets { words, bases, deltas, end, record: up(end, 4096) }
    }

    /// The exponents of an `MXFP4_S2` record, of W1 `[n_mid, k_lat / 32]` and of W2 `[k_lat, n_mid / 32]`: the
    /// packed ones, and only for a far row those that `MXFP4` has.
    pub fn mxfp4_s2_exponents(&self, record: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (at, [_, s1, _, s2]) = (self.mxfp4_s2_offsets(), self.mxfp4_sub_offsets().0.map(|v| v as usize));
        let (blocks1, blocks2) = (self.k_lat / 32, self.n_mid / 32);
        let mut e1 = Vec::with_capacity(self.n_mid * blocks1);
        for (r, word) in record[at.words as usize..at.bases as usize].chunks_exact(8).enumerate() {
            let word = u64::from_le_bytes(word.try_into().unwrap());
            if word >> 56 & 1 == 1 {
                e1.extend_from_slice(&record[s1 + r * blocks1..][..blocks1]);
            } else {
                e1.extend((0..blocks1).map(|b| ((word & 255) + (word >> (8 + 2 * b) & 3)) as u8));
            }
        }
        let mut e2 = Vec::with_capacity(self.k_lat * blocks2);
        let deltas = record[at.deltas as usize..at.end as usize].chunks_exact(32);
        for (r, (&base, deltas)) in record[at.bases as usize..at.deltas as usize].iter().zip(deltas).enumerate() {
            if base == 255 {
                e2.extend_from_slice(&record[s2 + r * blocks2..][..blocks2]);
            } else {
                e2.extend((0..blocks2).map(|b| (base as u32 + (deltas[b % 32] as u32 >> (2 * (b / 32)) & 3)) as u8));
            }
        }
        (e1, e2)
    }

    /// Decodes one `MXFP4_S2` record into `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])`.
    pub fn mxfp4_s2_expert_decode(&self, record: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let [w1, s1, w2, s2] = self.mxfp4_sub_offsets().0.map(|v| v as usize);
        let (e1, e2) = self.mxfp4_s2_exponents(record);
        (mxfp4_matrix_decode(&record[w1..s1], &e1, self.n_mid, self.k_lat), mxfp4_matrix_decode(&record[w2..s2], &e2, self.k_lat, self.n_mid))
    }
}

/// The record of format 22 for one of `MXFP4`, by ADR-013 §4.1 and nothing else: what the tests of this crate, which
/// `sparkplug-mxfp4s2` is built on, have in place of its packer.
#[cfg(test)]
pub(crate) fn mxfp4_s2_record(g: ExpertGeom, mxfp4: &[u8]) -> Vec<u8> {
    let (at, ([_, s1, w2, s2], size)) = (g.mxfp4_s2_offsets(), g.mxfp4_sub_offsets());
    assert_eq!(mxfp4.len() as u64, size);
    let near = |e: &[u8]| {
        let min = *e.iter().min().unwrap();
        (*e.iter().max().unwrap() - min <= 3).then_some(min)
    };
    let mut record = mxfp4.to_vec();
    for e in mxfp4[s1 as usize..w2 as usize].chunks(g.k_lat / 32) {
        let word = match near(e) {
            Some(min) if e.len() <= 24 => e.iter().enumerate().fold(min as u64, |w, (b, &v)| w | ((v - min) as u64) << (8 + 2 * b)),
            _ => 1 << 56,
        };
        record.extend(word.to_le_bytes());
    }
    let (mut bases, mut deltas) = (Vec::new(), Vec::new());
    for e in mxfp4[s2 as usize..].chunks(g.n_mid / 32) {
        let min = near(e).filter(|&min| e.len() == 128 && min != 255);
        bases.push(min.unwrap_or(255));
        deltas.extend((0..32).map(|l| min.map_or(0, |min| (0..4).fold(0, |d, i| d | (e[l + 32 * i] - min) << (2 * i)))));
    }
    record.extend(bases);
    record.extend(deltas);
    assert_eq!(record.len() as u64, at.end);
    record.resize(at.record as usize, 0);
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layouts::{mxfp4_expert_decode, ALIGN_TILE};

    const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
    /// W1 rows of two blocks; W2 rows of 128, which can be packed.
    const SLIM: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 64 };

    /// An `MXFP4` record: codes that differ from byte to byte, and the given exponents.
    fn mxfp4(g: ExpertGeom, e1: impl Fn(usize, usize) -> u8, e2: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let codes = |seed: usize| (0..g.n_mid * g.k_lat / 2).map(move |i| ((i + seed).wrapping_mul(0x9E37_79B9) >> 16) as u8);
        let plane = |rows: usize, blocks: usize, e: &dyn Fn(usize, usize) -> u8| (0..rows * blocks).map(|i| e(i / blocks, i % blocks)).collect::<Vec<u8>>();
        let mut record: Vec<u8> = codes(1).collect();
        record.extend(plane(g.n_mid, g.k_lat / 32, &e1));
        record.extend(codes(2));
        record.extend(plane(g.k_lat, g.n_mid / 32, &e2));
        assert_eq!(record.len() as u64, g.mxfp4_sub_offsets().1);
        record
    }

    fn bits((w1, w2): (Vec<f32>, Vec<f32>)) -> Vec<u32> {
        [w1, w2].concat().into_iter().map(f32::to_bits).collect()
    }

    #[test]
    fn the_record_is_the_documented_one() {
        // ADR-013 §4.2.
        let at = NANO.mxfp4_s2_offsets();
        assert_eq!(at, Mxfp4S2Offsets { words: 3_342_336, bases: 3_375_104, deltas: 3_375_872, end: 3_400_448, record: 3_403_776 });
        // What a kernel reads of an expert without far rows: the codes and the region.
        assert_eq!(2 * (4096 * 768 / 2) + (at.end - at.words), 3_203_840);
        // The kernels load the region by lines, and an expert starts on a page.
        assert!([at.words, at.bases, at.deltas].iter().all(|v| v % ALIGN_TILE == 0));
        assert_eq!((at.record / 4096, 512 * at.record), (831, 831 << 21));
        // Of any geometry: the parts one behind the other, and less than a page of zeros.
        let g = ExpertGeom { n_mid: 256, k_lat: 64 };
        assert_eq!(g.mxfp4_s2_offsets(), Mxfp4S2Offsets { words: 17_408, bases: 19_456, deltas: 19_520, end: 21_568, record: 24_576 });
    }

    /// Bytes written by hand, so that neither the packer above nor another decoder is what the formula is held to.
    #[test]
    fn a_word_and_a_base_by_hand() {
        let (at, [_, s1, _, s2]) = (SLIM.mxfp4_s2_offsets(), SLIM.mxfp4_sub_offsets().0);
        let mut record = vec![0u8; at.record as usize];
        // Row 5 of W1 is 120, 123. Row 6 has bit 56, and its bytes in W1's own plane are 7 and 250.
        record[at.words as usize + 8 * 5..][..8].copy_from_slice(&[120, 0b1100, 0, 0, 0, 0, 0, 0]);
        record[at.words as usize + 8 * 6 + 7] = 1;
        record[s1 as usize + 2 * 6..][..2].copy_from_slice(&[7, 250]);
        // Row 1 of W2 is 100 but for blocks 3, 35, 67 and 99, which are lane 3's: 101, 102, 103 and 100. Row 2 is
        // far: block 127 of it is 9.
        record[at.bases as usize..][..3].copy_from_slice(&[0, 100, 255]);
        record[at.deltas as usize + 32 + 3] = 0b00_11_10_01;
        record[s2 as usize + 128 * 2 + 127] = 9;
        let (e1, e2) = SLIM.mxfp4_s2_exponents(&record);
        assert_eq!((e1.len(), e2.len()), (4096 * 2, 64 * 128));
        assert_eq!(e1[8..16], [0, 0, 120, 123, 7, 250, 0, 0]);
        let row = &e2[128..256];
        assert_eq!([row[3], row[35], row[67], row[99]], [101, 102, 103, 100]);
        assert!(row.iter().enumerate().all(|(b, &e)| b % 32 == 3 || e == 100));
        assert_eq!((e2[..128].iter().max(), e2[256 + 126], e2[256 + 127]), (Some(&0), 0, 9));
    }

    /// Every least exponent there is, 0 … 252, with every delta in every block of a row, W1's and W2's.
    #[test]
    fn every_exponent_reads_back_in_every_place() {
        let (mut seen1, mut seen2) = (vec![false; 253 * 4 * 24], vec![false; 253 * 4 * 128]);
        for shift in 0..2 {
            // Four blocks side by side have the four deltas, so `least` is the least of the row.
            let least = |r: usize| (r % 256).min(252);
            let delta = |r: usize, b: usize| (r / 256 + shift + b + b / 32) % 4;
            let e = |r: usize, b: usize| (least(r) + delta(r, b)) as u8;
            let src = mxfp4(NANO, e, e);
            let record = mxfp4_s2_record(NANO, &src);
            let (at, [_, s1, w2, s2]) = (NANO.mxfp4_s2_offsets(), NANO.mxfp4_sub_offsets().0.map(|v| v as usize));
            // No row is far.
            assert!(record[at.words as usize..at.bases as usize].chunks(8).all(|w| w[7] == 0));
            assert!(record[at.bases as usize..at.deltas as usize].iter().all(|&b| b != 255));
            let (d1, d2) = NANO.mxfp4_s2_exponents(&record);
            assert!(d1 == src[s1..w2] && d2 == src[s2..]);
            for (seen, rows, blocks) in [(&mut seen1, 4096, 24), (&mut seen2, 768, 128)] {
                (0..rows * blocks).map(|i| (i / blocks, i % blocks)).for_each(|(r, b)| seen[(least(r) * 4 + delta(r, b)) * blocks + b] = true);
            }
        }
        assert!(seen1.iter().chain(&seen2).all(|&s| s));
    }

    /// Spans of 3 and of 4, at both ends of the byte: 0, and 255, which is no number and stays none.
    #[test]
    fn a_span_of_three_is_packed_and_one_of_four_is_not() {
        let rows: [([u8; 2], bool); 8] =
            [([0, 0], true), ([0, 3], true), ([3, 0], true), ([0, 4], false), ([252, 255], true), ([251, 255], false), ([255, 255], true), ([0, 255], false)];
        // W2: the first block has the one, block 77 the other, and the rest the first. A row of nothing but 255 is far.
        let src = mxfp4(SLIM, |r, b| rows[r % 8].0[b], |r, b| rows[r % 8].0[(b == 77) as usize]);
        let record = mxfp4_s2_record(SLIM, &src);
        let (at, [_, s1, w2, s2]) = (SLIM.mxfp4_s2_offsets(), SLIM.mxfp4_sub_offsets().0.map(|v| v as usize));
        for r in 0..64 {
            let word = u64::from_le_bytes(record[at.words as usize + 8 * r..][..8].try_into().unwrap());
            assert_eq!(word == 1 << 56, !rows[r % 8].1, "row {r} of W1: {word:#x}");
            assert_eq!(record[at.bases as usize + r] == 255, !rows[r % 8].1 || r % 8 == 6, "row {r} of W2");
        }
        let (e1, e2) = SLIM.mxfp4_s2_exponents(&record);
        assert!(e1 == src[s1..w2] && e2 == src[s2..]);
        assert_eq!(bits(SLIM.mxfp4_s2_expert_decode(&record)), bits(mxfp4_expert_decode(&src, SLIM)));
    }

    /// What a kernel may leave unread: other bytes there change nothing. A far row has its exponents nowhere else.
    #[test]
    fn a_packed_row_is_read_from_the_region_and_a_far_one_from_its_plane() {
        // Every fifth row is far.
        let e = |r: usize, b: usize| 110 + (r % 20) as u8 + if r % 5 == 0 { 9 * (b % 2) as u8 } else { (b % 4) as u8 };
        let src = mxfp4(SLIM, e, e);
        let want = SLIM.mxfp4_s2_exponents(&mxfp4_s2_record(SLIM, &src));
        let mut record = mxfp4_s2_record(SLIM, &src);
        let [_, s1, w2, s2] = SLIM.mxfp4_sub_offsets().0.map(|v| v as usize);
        for (plane, blocks) in [(s1..w2, 2), (s2..src.len(), 128)] {
            for (r, row) in record[plane].chunks_mut(blocks).enumerate().filter(|(r, _)| r % 5 != 0) {
                row.fill(r as u8 ^ 0x5A);
            }
        }
        assert!(SLIM.mxfp4_s2_exponents(&record) == want);
        record[s1 + 2 * 10] ^= 1;
        record[s2 + 128 * 15 + 127] ^= 1;
        let (e1, e2) = SLIM.mxfp4_s2_exponents(&record);
        let differ = |a: &[u8], b: &[u8]| (0..a.len()).filter(|&i| a[i] != b[i]).collect::<Vec<_>>();
        assert_eq!((differ(&e1, &want.0), differ(&e2, &want.1)), (vec![2 * 10], vec![128 * 15 + 127]));
    }

    /// 25 blocks do not fit a word, and the bytes of deltas are laid out for 128: such rows are far, however near
    /// their exponents are.
    #[test]
    fn a_row_with_another_number_of_blocks_is_far() {
        for (g, far1) in [(ExpertGeom { n_mid: 256, k_lat: 800 }, true), (ExpertGeom { n_mid: 256, k_lat: 768 }, false)] {
            let src = mxfp4(g, |r, _| r as u8, |r, _| (r % 255) as u8);
            let record = mxfp4_s2_record(g, &src);
            let at = g.mxfp4_s2_offsets();
            assert!(record[at.words as usize..at.bases as usize].chunks(8).all(|w| (w[7] == 1) == far1));
            assert!(record[at.bases as usize..at.deltas as usize].iter().all(|&b| b == 255));
            assert_eq!(bits(g.mxfp4_s2_expert_decode(&record)), bits(mxfp4_expert_decode(&src, g)));
        }
    }
}

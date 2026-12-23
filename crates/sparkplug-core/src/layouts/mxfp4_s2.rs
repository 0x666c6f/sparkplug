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
use std::fmt;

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

/// The most blocks that a word of W1 has the deltas of.
const W1_BLOCKS: usize = 24;
/// The number of blocks that the bytes of deltas of a row of W2 are laid out for.
const W2_BLOCKS: usize = 128;

/// Why bytes are no `MXFP4_S2` record of a geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mxfp4S2Error {
    /// Rows that are no whole blocks of 32 columns, or a record of more bytes than 64 bits count.
    Geometry { n_mid: usize, k_lat: usize },
    /// The bytes end before the region does.
    Short { n_mid: usize, k_lat: usize, bytes: u64, end: u64 },
    /// A row of `blocks` exponents that is not marked as a far one, of W1 (`matrix` 1) or of W2 (2): with that
    /// number it has no packed form, and only a damaged record says that it has.
    Packed { matrix: u8, row: usize, blocks: usize },
}

impl fmt::Display for Mxfp4S2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Mxfp4S2Error::Geometry { n_mid, k_lat } => {
                write!(f, "[{n_mid}, {k_lat}] is no geometry of an MXFP4_S2 record: blocks of 32 columns, and a size that 64 bits count")
            }
            Mxfp4S2Error::Short { n_mid, k_lat, bytes, end } => {
                write!(f, "{bytes} bytes are no MXFP4_S2 record of [{n_mid}, {k_lat}], whose S2 region ends at {end}")
            }
            Mxfp4S2Error::Packed { matrix: 1, row, blocks } => {
                write!(f, "damaged MXFP4_S2 record: row {row} of W1 is said to be packed, and a word has {W1_BLOCKS} blocks at most, not {blocks}")
            }
            Mxfp4S2Error::Packed { matrix, row, blocks } => {
                write!(f, "damaged MXFP4_S2 record: row {row} of W{matrix} is said to be packed, and the deltas are those of {W2_BLOCKS} blocks, not {blocks}")
            }
        }
    }
}

impl std::error::Error for Mxfp4S2Error {}

impl ExpertGeom {
    pub fn mxfp4_s2_offsets(&self) -> Mxfp4S2Offsets {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let words = self.mxfp4_sub_offsets().1;
        let bases = words + 8 * n;
        let deltas = bases + k;
        let end = deltas + 32 * k;
        Mxfp4S2Offsets { words, bases, deltas, end, record: up(end, 4096) }
    }

    /// [`ExpertGeom::mxfp4_s2_offsets`] of a geometry from a file: none where a record has more bytes than 64 bits count.
    pub fn try_mxfp4_s2_offsets(&self) -> Result<Mxfp4S2Offsets, Mxfp4S2Error> {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        // No sum on the way to `record` is larger than this one.
        let most = |nk: u64| nk.checked_add(nk / 16)?.checked_add(n.checked_mul(8)?)?.checked_add(k.checked_mul(33)?)?.checked_add(4095);
        match n.checked_mul(k).and_then(most) {
            Some(_) => Ok(self.mxfp4_s2_offsets()),
            None => Err(Mxfp4S2Error::Geometry { n_mid: self.n_mid, k_lat: self.k_lat }),
        }
    }

    /// The exponents of an `MXFP4_S2` record, of W1 `[n_mid, k_lat / 32]` and of W2 `[k_lat, n_mid / 32]`: the
    /// packed ones, and only for a far row those that `MXFP4` has. A record from a file may be damaged: one that is
    /// too short, or of which a row is said to be packed that has no packed form, is an error here and never a
    /// panic or exponents that mean nothing.
    pub fn try_mxfp4_s2_exponents(&self, record: &[u8]) -> Result<(Vec<u8>, Vec<u8>), Mxfp4S2Error> {
        self.s2_exponents(record, true)
    }

    /// [`ExpertGeom::try_mxfp4_s2_exponents`] of a record that the caller knows to be good: the same exponents. Of
    /// a damaged one it has what it always had, a row of up to 28 blocks of W1 or 512 of W2 read as a packed one,
    /// and where that is not defined either it panics with the error, in every build.
    pub fn mxfp4_s2_exponents(&self, record: &[u8]) -> (Vec<u8>, Vec<u8>) {
        self.s2_exponents(record, false).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `strict` holds every row to the format; without it a row has to be one that the shifts below are defined for.
    #[inline]
    fn s2_exponents(&self, record: &[u8], strict: bool) -> Result<(Vec<u8>, Vec<u8>), Mxfp4S2Error> {
        let (n_mid, k_lat) = (self.n_mid, self.k_lat);
        let at = self.try_mxfp4_s2_offsets()?;
        if strict && (n_mid % 32 != 0 || k_lat % 32 != 0) {
            return Err(Mxfp4S2Error::Geometry { n_mid, k_lat });
        }
        // Every index below is less than `end`.
        if (record.len() as u64) < at.end {
            return Err(Mxfp4S2Error::Short { n_mid, k_lat, bytes: record.len() as u64, end: at.end });
        }
        let [_, s1, _, s2] = self.mxfp4_sub_offsets().0.map(|v| v as usize);
        let (blocks1, blocks2) = (k_lat / 32, n_mid / 32);
        // A word ends with the delta of block 27, and a byte of deltas shifted as a `u32` with that of block 511.
        let packed1 = blocks1 <= if strict { W1_BLOCKS } else { 28 };
        let packed2 = if strict { blocks2 == W2_BLOCKS } else { blocks2 <= 512 };
        let mut e1 = Vec::with_capacity(n_mid * blocks1);
        for (r, word) in record[at.words as usize..at.bases as usize].chunks_exact(8).enumerate() {
            let word = u64::from_le_bytes(word.try_into().unwrap());
            if word >> 56 & 1 == 1 {
                e1.extend_from_slice(&record[s1 + r * blocks1..][..blocks1]);
            } else if packed1 {
                e1.extend((0..blocks1).map(|b| ((word & 255) + (word >> (8 + 2 * b) & 3)) as u8));
            } else {
                return Err(Mxfp4S2Error::Packed { matrix: 1, row: r, blocks: blocks1 });
            }
        }
        let mut e2 = Vec::with_capacity(k_lat * blocks2);
        let deltas = record[at.deltas as usize..at.end as usize].chunks_exact(32);
        for (r, (&base, deltas)) in record[at.bases as usize..at.deltas as usize].iter().zip(deltas).enumerate() {
            if base == 255 {
                e2.extend_from_slice(&record[s2 + r * blocks2..][..blocks2]);
            } else if packed2 {
                e2.extend((0..blocks2).map(|b| (base as u32 + (deltas[b % 32] as u32 >> (2 * (b / 32)) & 3)) as u8));
            } else {
                return Err(Mxfp4S2Error::Packed { matrix: 2, row: r, blocks: blocks2 });
            }
        }
        Ok((e1, e2))
    }

    /// Decodes one `MXFP4_S2` record into `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])`, or says why it is none.
    pub fn try_mxfp4_s2_expert_decode(&self, record: &[u8]) -> Result<(Vec<f32>, Vec<f32>), Mxfp4S2Error> {
        let (e1, e2) = self.try_mxfp4_s2_exponents(record)?;
        let [w1, s1, w2, s2] = self.mxfp4_sub_offsets().0.map(|v| v as usize);
        Ok((mxfp4_matrix_decode(&record[w1..s1], &e1, self.n_mid, self.k_lat), mxfp4_matrix_decode(&record[w2..s2], &e2, self.k_lat, self.n_mid)))
    }

    /// Decodes one `MXFP4_S2` record that the caller knows to be good into `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])`.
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

    /// `mxfp4_s2_exponents` as it was before a damaged record was an error, to the letter: what a good record is held
    /// to, and what shows where the old one had no answer.
    fn previous(g: ExpertGeom, record: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (at, [_, s1, _, s2]) = (g.mxfp4_s2_offsets(), g.mxfp4_sub_offsets().0.map(|v| v as usize));
        let (blocks1, blocks2) = (g.k_lat / 32, g.n_mid / 32);
        let mut e1 = Vec::with_capacity(g.n_mid * blocks1);
        for (r, word) in record[at.words as usize..at.bases as usize].chunks_exact(8).enumerate() {
            let word = u64::from_le_bytes(word.try_into().unwrap());
            if word >> 56 & 1 == 1 {
                e1.extend_from_slice(&record[s1 + r * blocks1..][..blocks1]);
            } else {
                e1.extend((0..blocks1).map(|b| ((word & 255) + (word >> (8 + 2 * b) & 3)) as u8));
            }
        }
        let mut e2 = Vec::with_capacity(g.k_lat * blocks2);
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

    fn panics<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> Option<String> {
        let why = std::panic::catch_unwind(f).err()?;
        Some(why.downcast_ref::<String>().cloned().or_else(|| why.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())
    }

    /// The defect: a word without bit 56 in a record whose rows of W1 have 29 blocks or more. The delta of block 28
    /// would be 64 bits to the right, which panicked where shifts are checked and was another block's delta elsewhere.
    #[test]
    fn a_packed_row_of_w1_with_more_blocks_than_a_word_has_is_an_error() {
        for blocks in [25, 28, 29, 32, 64, 250] {
            let g = ExpertGeom { n_mid: 64, k_lat: 32 * blocks };
            let at = g.mxfp4_s2_offsets();
            // Every row is far, as the format has it for this number of blocks, and W2's as well: a good record.
            let mut record = vec![0u8; at.record as usize];
            record[at.words as usize..at.bases as usize].chunks_exact_mut(8).for_each(|w| w[7] = 1);
            record[at.bases as usize..at.deltas as usize].fill(255);
            let good = g.try_mxfp4_s2_exponents(&record).unwrap();
            assert!(good == previous(g, &record) && good == g.mxfp4_s2_exponents(&record), "{blocks} blocks");
            // One bit of row 37 is lost.
            record[at.words as usize + 8 * 37 + 7] = 0;
            let damaged = Mxfp4S2Error::Packed { matrix: 1, row: 37, blocks };
            assert_eq!(g.try_mxfp4_s2_exponents(&record), Err(damaged), "{blocks} blocks");
            assert_eq!(g.try_mxfp4_s2_expert_decode(&record).unwrap_err(), damaged, "{blocks} blocks");
            let message = format!("damaged MXFP4_S2 record: row 37 of W1 is said to be packed, and a word has 24 blocks at most, not {blocks}");
            assert_eq!(damaged.to_string(), message);
            if blocks <= 28 {
                // The shifts are defined, and what holds to the old exponents still gets them.
                assert!(g.mxfp4_s2_exponents(&record) == previous(g, &record), "{blocks} blocks");
            } else {
                assert_eq!(panics(|| g.mxfp4_s2_exponents(&record)), Some(message), "{blocks} blocks");
                #[cfg(debug_assertions)]
                assert_eq!(panics(|| previous(g, &record)).as_deref(), Some("attempt to shift right with overflow"), "{blocks} blocks");
            }
        }
    }

    /// W2's twin: the bytes of deltas are those of 128 blocks, and from 513 on the old shift was one of 32 bits or more.
    #[test]
    fn a_packed_row_of_w2_with_another_number_of_blocks_is_an_error() {
        for blocks in [1, 2, 127, 129, 512, 513, 600] {
            let g = ExpertGeom { n_mid: 32 * blocks, k_lat: 32 };
            let at = g.mxfp4_s2_offsets();
            let mut record = vec![0u8; at.record as usize];
            record[at.bases as usize..at.deltas as usize].fill(255);
            let good = g.try_mxfp4_s2_exponents(&record).unwrap();
            assert!(good == previous(g, &record) && good == g.mxfp4_s2_exponents(&record), "{blocks} blocks");
            record[at.bases as usize + 9] = 120;
            let damaged = Mxfp4S2Error::Packed { matrix: 2, row: 9, blocks };
            assert_eq!(g.try_mxfp4_s2_exponents(&record), Err(damaged), "{blocks} blocks");
            let message = format!("damaged MXFP4_S2 record: row 9 of W2 is said to be packed, and the deltas are those of 128 blocks, not {blocks}");
            assert_eq!(damaged.to_string(), message);
            if blocks <= 512 {
                assert!(g.mxfp4_s2_exponents(&record) == previous(g, &record), "{blocks} blocks");
            } else {
                assert_eq!(panics(|| g.mxfp4_s2_exponents(&record)), Some(message), "{blocks} blocks");
                #[cfg(debug_assertions)]
                assert_eq!(panics(|| previous(g, &record)).as_deref(), Some("attempt to shift right with overflow"), "{blocks} blocks");
            }
        }
    }

    /// A record that ends early, and shapes that are none: errors that say so, where there were a slice out of range
    /// and a product that 64 bits do not hold.
    #[test]
    fn a_short_record_and_a_shape_that_is_none_are_errors() {
        let at = SLIM.mxfp4_s2_offsets();
        let record = mxfp4_s2_record(SLIM, &mxfp4(SLIM, |r, b| (r + b) as u8, |r, b| (r + b % 3) as u8));
        // The zeros behind the region are not needed, and its last byte is.
        assert!(SLIM.try_mxfp4_s2_exponents(&record[..at.end as usize]) == SLIM.try_mxfp4_s2_exponents(&record));
        for bytes in [at.end - 1, at.words, 0] {
            let short = Mxfp4S2Error::Short { n_mid: 4096, k_lat: 64, bytes, end: at.end };
            assert_eq!(SLIM.try_mxfp4_s2_exponents(&record[..bytes as usize]), Err(short));
            assert_eq!(SLIM.try_mxfp4_s2_expert_decode(&record[..bytes as usize]).unwrap_err(), short);
            assert_eq!(short.to_string(), format!("{bytes} bytes are no MXFP4_S2 record of [4096, 64], whose S2 region ends at {}", at.end));
            assert_eq!(panics(|| SLIM.mxfp4_s2_exponents(&record[..bytes as usize])), Some(short.to_string()));
            assert!(panics(|| previous(SLIM, &record[..bytes as usize])).is_some());
        }
        for (n_mid, k_lat) in [(usize::MAX, 64), (64, usize::MAX), (1 << 32, 1 << 32), (u32::MAX as usize, u32::MAX as usize), (1 << 61, 32)] {
            let g = ExpertGeom { n_mid, k_lat };
            let none = Mxfp4S2Error::Geometry { n_mid, k_lat };
            assert_eq!((g.try_mxfp4_s2_offsets(), g.try_mxfp4_s2_exponents(&record)), (Err(none), Err(none)), "{g:?}");
            assert_eq!(panics(|| g.mxfp4_s2_exponents(&record)), Some(none.to_string()), "{g:?}");
        }
        // Columns that are no whole blocks: a matrix of them has no scale for the last of a row.
        for (n_mid, k_lat) in [(32, 33), (40, 32), (1, 3)] {
            let g = ExpertGeom { n_mid, k_lat };
            let record = vec![0u8; g.mxfp4_s2_offsets().record as usize];
            assert_eq!(g.try_mxfp4_s2_expert_decode(&record).unwrap_err(), Mxfp4S2Error::Geometry { n_mid, k_lat }, "{g:?}");
        }
        // The largest that there is room to count, and any that is counted, has the offsets it had.
        let g = ExpertGeom { n_mid: 1 << 31, k_lat: 1 << 31 };
        assert_eq!(g.try_mxfp4_s2_offsets(), Ok(g.mxfp4_s2_offsets()));
        assert_eq!((NANO.try_mxfp4_s2_offsets(), SLIM.try_mxfp4_s2_offsets()), (Ok(NANO.mxfp4_s2_offsets()), Ok(at)));
    }

    /// A good record has the exponents and the weights that it had, bit for bit, from the checked decoder and from the
    /// old name: near rows and far ones of both matrices, in every geometry with a packed form and in some without.
    #[test]
    fn a_good_record_decodes_as_it_did_before() {
        let geometries = [
            NANO,
            SLIM,
            ExpertGeom { n_mid: 4096, k_lat: 32 },
            ExpertGeom { n_mid: 256, k_lat: 800 },
            ExpertGeom { n_mid: 64, k_lat: 1024 },
            ExpertGeom { n_mid: 32, k_lat: 32 },
        ];
        for (i, g) in geometries.into_iter().enumerate() {
            for seed in 0..3usize {
                // Every seventh row is far, and so is one that reaches 255; the others have all four deltas.
                let e = move |r: usize, b: usize| {
                    let least = (r * 37 + seed * 101 + i) % 253;
                    (if r % 7 == seed { (least + 11 * (b % 2)).min(255) } else { least + (b + r + seed) % 4 }) as u8
                };
                let src = mxfp4(g, e, |r, b| e(r + 3, b + 1));
                let record = mxfp4_s2_record(g, &src);
                let [_, s1, w2, s2] = g.mxfp4_sub_offsets().0.map(|v| v as usize);
                let want = previous(g, &record);
                assert!(want.0 == src[s1..w2] && want.1 == src[s2..], "{g:?}");
                assert!(g.try_mxfp4_s2_exponents(&record).as_ref() == Ok(&want) && g.mxfp4_s2_exponents(&record) == want, "{g:?}");
                if g.n_mid * g.k_lat <= 4096 * 64 {
                    let weights = bits(mxfp4_expert_decode(&src, g));
                    assert!(bits(g.try_mxfp4_s2_expert_decode(&record).unwrap()) == weights && bits(g.mxfp4_s2_expert_decode(&record)) == weights, "{g:?}");
                }
            }
        }
    }

    /// Bytes of any kind in a geometry that has the packed forms: no row can be damaged in the way above, and the
    /// checked decoder has what the old one had.
    #[test]
    fn any_bytes_of_a_geometry_with_packed_forms_decode_as_before() {
        for g in [SLIM, ExpertGeom { n_mid: 4096, k_lat: 768 }] {
            let at = g.mxfp4_s2_offsets();
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            let record: Vec<u8> =
                (0..at.record).map(|_| (x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407), (x >> 56) as u8).1).collect();
            assert!(g.try_mxfp4_s2_exponents(&record) == Ok(previous(g, &record)), "{g:?}");
        }
    }

    /// CPU time of the decoder of a record of the real geometry, old and new. Not a test: `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn cpu_time_of_the_exponents_of_a_record() {
        let e = |r: usize, b: usize| (100 + r % 50 + if r % 9 == 0 { 9 * (b % 2) } else { b % 4 }) as u8;
        let record = mxfp4_s2_record(NANO, &mxfp4(NANO, e, e));
        let time = |f: &dyn Fn() -> (Vec<u8>, Vec<u8>)| {
            let mut best = f64::MAX;
            for _ in 0..15 {
                let t = std::time::Instant::now();
                (0..200).for_each(|_| drop(std::hint::black_box(f())));
                best = best.min(t.elapsed().as_secs_f64() / 200.0);
            }
            best * 1e6
        };
        let (old, legacy, checked) =
            (time(&|| previous(NANO, &record)), time(&|| NANO.mxfp4_s2_exponents(&record)), time(&|| NANO.try_mxfp4_s2_exponents(&record).unwrap()));
        println!(
            "mxfp4_s2 exponents of [4096, 768], µs a record, best of 15: before {old:.1}, mxfp4_s2_exponents {legacy:.1}, try_mxfp4_s2_exponents {checked:.1}"
        );
    }
}

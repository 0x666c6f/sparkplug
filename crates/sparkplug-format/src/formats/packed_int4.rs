//! `PACKED_INT4G256` (docs/MUSE_W7.md §2): the 4-bit codes of a release with their scales and their
//! fractional offsets, moved into the order that kernels read, and back. Nothing here is quantized, and
//! the one number computed is the factor at the end of a table's row.
use rayon::prelude::*;
use sparkplug_core::layouts::packed_int4::{decode_row, row_stride, row_sub_offsets, tile_stride, tile_sub_offsets, RUN};

use super::frag;

/// Rows of a matrix of `k` columns, one after the other, as the release has them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rows {
    pub k: usize,
    /// `[rows, k / 2]`; the even column is the low half of a byte.
    pub codes: Vec<u8>,
    /// FP16 `[rows, k / 256]`.
    pub scales: Vec<u8>,
    /// FP16 `[rows, k / 256]`.
    pub offsets: Vec<u8>,
}

impl Rows {
    pub fn new(k: usize) -> Rows {
        assert!(k > 0 && k % RUN == 0, "packed INT4 rows of {k} columns");
        Rows { k, ..Default::default() }
    }

    /// The number of rows.
    pub fn n(&self) -> usize {
        self.codes.len() / (self.k / 2)
    }

    fn row(&self, r: usize) -> [&[u8]; 3] {
        let (codes, params) = (self.k / 2, self.k / RUN * 2);
        [&self.codes[r * codes..][..codes], &self.scales[r * params..][..params], &self.offsets[r * params..][..params]]
    }

    fn code(&self, r: usize, c: usize) -> u8 {
        self.codes[r * self.k / 2 + c / 2] >> (c % 2 * 4) & 0xF
    }
}

/// The 16-row tiles of a matrix.
pub fn pack_tiles(m: &Rows) -> Vec<u8> {
    let (k, n, stride) = (m.k, m.n(), tile_stride(m.k as u64) as usize);
    assert!(n % 16 == 0, "PACKED_INT4G256 has tiles of 16 rows, and there are {n}");
    let [_, scales, offsets, _] = tile_sub_offsets(k as u64).map(|o| o as usize);
    let mut out = vec![0u8; n / 16 * stride];
    out.par_chunks_mut(stride).enumerate().for_each(|(t, tile)| {
        for (i, word) in tile[..scales].chunks_exact_mut(4).enumerate() {
            let (first, lane) = (i / 32 * 16, i % 32);
            let code = |e: usize| {
                let (r, c) = frag(lane, e);
                (m.code(16 * t + r, first + c) as u32) << (4 * e)
            };
            word.copy_from_slice(&(0..8).fold(0, |w, e| w | code(e)).to_le_bytes());
        }
        for r in 0..16 {
            let [_, s, o] = m.row(16 * t + r);
            for run in 0..k / RUN {
                let at = (16 * run + r) * 2;
                tile[scales + at..][..2].copy_from_slice(&s[2 * run..][..2]);
                tile[offsets + at..][..2].copy_from_slice(&o[2 * run..][..2]);
            }
        }
    });
    out
}

/// What the release says of the rows of a tile: [`pack_tiles`] undone.
pub fn unpack_tile(tile: &[u8], k: usize) -> Rows {
    let [_, scales, offsets, _] = tile_sub_offsets(k as u64).map(|o| o as usize);
    let params = k / RUN * 2;
    let mut m = Rows { k, codes: vec![0; 8 * k], scales: vec![0; 16 * params], offsets: vec![0; 16 * params] };
    for (i, word) in tile[..scales].chunks_exact(4).enumerate() {
        let (word, first, lane) = (u32::from_le_bytes(word.try_into().unwrap()), i / 32 * 16, i % 32);
        for e in 0..8 {
            let (r, c) = frag(lane, e);
            m.codes[(r * k + first + c) / 2] |= ((word >> (4 * e) & 0xF) as u8) << (c % 2 * 4);
        }
    }
    for r in 0..16 {
        for run in 0..k / RUN {
            let (from, to) = ((16 * run + r) * 2, r * params + 2 * run);
            m.scales[to..to + 2].copy_from_slice(&tile[scales + from..][..2]);
            m.offsets[to..to + 2].copy_from_slice(&tile[offsets + from..][..2]);
        }
    }
    m
}

/// The rows of a table. Each ends with `1 / √(mean(w²) + eps)` of its weights.
pub fn pack_rows(m: &Rows, eps: f64) -> Vec<u8> {
    let (k, stride) = (m.k, row_stride(m.k as u64) as usize);
    let at = row_sub_offsets(k as u64).map(|o| o as usize);
    let mut out = vec![0u8; m.n() * stride];
    out.par_chunks_mut(stride).enumerate().for_each(|(r, row)| {
        for (part, at) in m.row(r).into_iter().zip(at) {
            row[at..at + part.len()].copy_from_slice(part);
        }
        let factor = rms_factor(&decode_row(row, k), eps);
        row[at[3]..at[3] + 4].copy_from_slice(&factor.to_le_bytes());
    });
    out
}

/// What the release says of a row of a table: [`pack_rows`] undone.
pub fn unpack_row(row: &[u8], k: usize) -> Rows {
    let at = row_sub_offsets(k as u64).map(|o| o as usize);
    Rows { k, codes: row[..at[1]].to_vec(), scales: row[at[1]..at[2]].to_vec(), offsets: row[at[2]..at[3]].to_vec() }
}

/// `1 / √(mean(w²) + eps)`, rounded once.
pub fn rms_factor(w: &[f32], eps: f64) -> f32 {
    let ms = w.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / w.len() as f64;
    (ms + eps).sqrt().recip() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::packed_int4::{decode, row_factor, values};

    /// Rows whose codes and parameters all differ from their neighbours'.
    fn rows(n: usize, k: usize) -> Rows {
        let bytes = |n: usize, salt: usize| (0..n).map(|i| ((i * 151 + i / 253 + salt) % 251) as u8).collect::<Vec<u8>>();
        // The high byte of an FP16 below 0x40 is a number below two.
        let halves = |salt: usize| bytes(n * k / RUN * 2, salt).into_iter().enumerate().map(|(i, b)| if i % 2 == 1 { b % 0x40 } else { b }).collect();
        Rows { k, codes: bytes(n * k / 2, 1), scales: halves(2), offsets: halves(3) }
    }

    fn u16_of(b: &[u8], i: usize) -> u16 {
        u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
    }

    /// The weights by the release's own words: `(q + offset) · scale`, where `q` alternates between the
    /// halves of a byte.
    fn weights(m: &Rows) -> Vec<f32> {
        let runs = m.k / RUN;
        let of = |r: usize, c: usize| values(u16_of(&m.offsets, r * runs + c / RUN), u16_of(&m.scales, r * runs + c / RUN))[m.code(r, c) as usize];
        (0..m.n()).flat_map(|r| (0..m.k).map(move |c| of(r, c))).collect()
    }

    #[test]
    fn tiles_hold_what_the_release_says_and_give_it_back() {
        for (n, k) in [(16, 256), (48, 768), (32, 1024)] {
            let m = rows(n, k);
            let packed = pack_tiles(&m);
            let stride = tile_stride(k as u64) as usize;
            assert_eq!(packed.len(), n / 16 * stride);
            assert_eq!(decode(&packed, n, k), weights(&m), "what a kernel reads");
            let back: Vec<Rows> = packed.chunks(stride).map(|t| unpack_tile(t, k)).collect();
            let join = |f: fn(&Rows) -> &Vec<u8>| back.iter().flat_map(|b| f(b).clone()).collect::<Vec<u8>>();
            assert_eq!((join(|b| &b.codes), join(|b| &b.scales), join(|b| &b.offsets)), (m.codes, m.scales, m.offsets));
        }
    }

    #[test]
    fn a_tile_ends_in_zeros() {
        let packed = pack_tiles(&rows(16, 256));
        assert_eq!(packed.len(), 2176);
        assert!(packed[2112..].iter().all(|b| *b == 0) && packed[2080..2112].iter().any(|b| *b != 0));
    }

    #[test]
    fn rows_of_a_table_end_with_their_factor() {
        let (n, k) = (3, 512);
        let m = rows(n, k);
        let packed = pack_rows(&m, 1e-5);
        let want = weights(&m);
        for (r, row) in packed.chunks(row_stride(k as u64) as usize).enumerate() {
            assert_eq!(decode_row(row, k), want[r * k..][..k]);
            let w = &want[r * k..][..k];
            let rms = (w.iter().map(|x| x * x).sum::<f32>() / k as f32 + 1e-5).sqrt();
            assert!((row_factor(row, k) * rms - 1.0).abs() < 1e-4, "row {r}: {} for an RMS of {rms}", row_factor(row, k));
            let back = unpack_row(row, k);
            assert_eq!([&back.codes[..], &back.scales, &back.offsets], m.row(r));
        }
        // Three, four: a mean square of 12.5, and what an ε does to nothing.
        assert_eq!(rms_factor(&[3.0, 4.0], 0.0), (12.5f64.sqrt().recip()) as f32);
        assert_eq!(rms_factor(&[0.0; 4], 0.25), 2.0);
    }
}

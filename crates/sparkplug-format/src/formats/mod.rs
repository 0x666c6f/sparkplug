//! Tensor format transforms (WEIGHT_FORMAT.md §6): quantizers, tile packers, expert importers.
pub mod fp8;
pub mod int4;
pub mod mxfp4;
pub mod mxfp8;
pub mod nvfp4;
pub mod packed_int4;
pub mod q2;
pub mod raw;
pub(crate) mod round;
pub mod w25;

/// The first of `w` that is NaN or infinite. No format of the artifact can hold such a weight: INT4
/// and MXFP8 would store some finite number in its place, and a raw copy poisons every activation
/// it meets. The converter and the quantizers refuse it ([`not_finite`]).
pub fn first_non_finite(w: &[f32]) -> Option<usize> {
    const BLOCK: usize = 4096;
    let block = w.chunks(BLOCK).position(|b| !b.iter().fold(true, |ok, x| ok & x.is_finite()))? * BLOCK;
    w[block..].iter().position(|x| !x.is_finite()).map(|i| block + i)
}

/// The refusal of element `i` of a tensor: `output.weight[3, 17] is NaN: a weight must be finite`.
pub fn not_finite(name: &str, shape: &[u64], i: usize, value: f32) -> String {
    let mut rest = i as u64;
    let mut at: Vec<u64> = shape.iter().rev().map(|&n| (rest % n.max(1), rest /= n.max(1)).0).collect();
    at.reverse();
    format!("{name}{at:?} is {value}: a weight must be finite")
}

/// Finite weights of every kind there is, 64 of a kind, for the tests that hold a codec to its definition.
#[cfg(test)]
pub(crate) fn weights_of_every_kind(seed: u64, rows: usize) -> Vec<f32> {
    let mut rng = crate::fixture::Rng::new(seed);
    let mut weight = |kind: usize| {
        let n = rng.normal();
        match kind {
            0 => n * 0.02,
            // Smaller than any normal number, near the end of FP32, and about where FP16 ends.
            1 => n * 1e-42,
            2 => (n * 1e38).clamp(f32::MIN, f32::MAX),
            3 => n * 30_000.0,
            // On one side of zero, or nearly the same number.
            4 => n.abs() * 0.02,
            5 => -5.0 - n.abs() * 1e-3,
            6 => 0.3 + n * 1e-7,
            // A few among zeros of both signs, and zeros alone.
            7 if rng.uniform() < 0.125 => n,
            7 | 8 => n * 0.0,
            // On a grid, where the ties are.
            9 => (rng.uniform() * 33.0).floor() * 0.0625 - 1.0,
            // Any magnitude below 2.
            _ => f32::from_bits(rng.next_u64() as u32 & 0xBFFF_FFFF),
        }
    };
    (0..rows * 64).map(|i| weight(i / 64 % 11)).collect()
}

/// Puts the codes of a tile's 16 `rows` in the order of its `words` (§6.2). A word has four pairs of columns: word `l` of
/// a 16×16 sub-tile has the pair `l % 4` of row `l / 4` and of the row eight below it, then the pair `l % 4 + 4` of both.
/// A pair is `N` bytes: one with two 4-bit codes, the even column in the low half, or two with one code each.
pub(crate) fn to_words<const N: usize>(rows: &[u8], words: &mut [u8]) {
    let (upper, lower) = rows.split_at(rows.len() / 2);
    let row = rows.len() / 16;
    for (r, (a, b)) in upper.chunks_exact(row).zip(lower.chunks_exact(row)).enumerate() {
        let sub_tiles = words.chunks_exact_mut(128 * N).zip(a.chunks_exact(8 * N).zip(b.chunks_exact(8 * N)));
        for (words, (a, b)) in sub_tiles {
            for (j, word) in words[16 * N * r..][..16 * N].chunks_exact_mut(4 * N).enumerate() {
                for (to, (from, pair)) in word.chunks_exact_mut(N).zip([(a, j), (b, j), (a, j + 4), (b, j + 4)]) {
                    to.copy_from_slice(&from[pair * N..][..N]);
                }
            }
        }
    }
}

/// [`to_words`] undone.
pub(crate) fn to_rows<const N: usize>(words: &[u8], rows: &mut [u8]) {
    let row = rows.len() / 16;
    let (upper, lower) = rows.split_at_mut(rows.len() / 2);
    for (r, (a, b)) in upper.chunks_exact_mut(row).zip(lower.chunks_exact_mut(row)).enumerate() {
        let sub_tiles = words.chunks_exact(128 * N).zip(a.chunks_exact_mut(8 * N).zip(b.chunks_exact_mut(8 * N)));
        for (words, (a, b)) in sub_tiles {
            let four = &words[16 * N * r..][..16 * N];
            for (second, to) in [a, b].into_iter().enumerate() {
                for (pair, to) in to.chunks_exact_mut(N).enumerate() {
                    to.copy_from_slice(&four[(pair % 4 * 4 + pair / 4 * 2 + second) * N..][..N]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::{frag_col, frag_row};

    /// Every code of three sub-tiles, against the order as the kernels' side has it.
    #[test]
    fn the_words_of_a_tile_have_its_codes_in_order() {
        const K: usize = 48;
        fn check<const N: usize>() {
            let code = |r: usize, c: usize| ((r * K + c) * 151 % 253) as u8 & if N == 1 { 0xF } else { 0xFF };
            // `per` codes to a byte, the first in the low half.
            let bytes = |codes: Vec<u8>, per: usize| -> Vec<u8> { codes.chunks(per).map(|c| c[0] | if per == 2 { c[1] << 4 } else { 0 }).collect() };
            let rows = bytes((0..16 * K).map(|i| code(i / K, i % K)).collect(), 2 / N);
            let place = |i: usize| code(frag_row(i / 8 % 32, i % 8), i / 256 * 16 + frag_col(i / 8 % 32, i % 8));
            let want = bytes((0..16 * K).map(place).collect(), 2 / N);
            let (mut words, mut back) = (vec![0; want.len()], vec![0; rows.len()]);
            to_words::<N>(&rows, &mut words);
            assert_eq!(words, want);
            to_rows::<N>(&words, &mut back);
            assert_eq!(back, rows);
        }
        check::<1>();
        check::<2>();
    }
}

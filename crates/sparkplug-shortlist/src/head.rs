//! The exact LM head: the matrix whose logits the two-stage head has to reproduce.
use std::ops::Range;

use rayon::prelude::*;

use crate::fp::{dot, widen, MAX_LEN};
use crate::ShortlistError;

/// Rows of one tile of the head planes (WEIGHT_FORMAT.md §6.7): what `head_int4_rescore` reads per candidate.
pub const TILE_ROWS: usize = 16;

/// The reference LM head `[vocab, dim]`, one vocabulary row per token id.
///
/// Its values are the head as the exact path multiplies it: for an INT4-g32 artifact the decoded
/// INT4 rows, for an FP16 plane the FP16 values. A logit is [`ExactHead::logit`]; "exact" and
/// "lossless" in this crate mean equal to it, bit for bit.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactHead {
    vocab: usize,
    dim: usize,
    rows: Vec<f32>,
    /// The digest of every row.
    digests: Vec<u64>,
}

/// One step of a digest. It is one-to-one in either argument, so two sequences that differ in a single
/// place never have the same digest; others do about once in 2⁶⁴. It tells heads apart that were mixed
/// up, not ones that were made to look alike.
fn digest(so_far: u64, next: u64) -> u64 {
    (so_far ^ next).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

impl ExactHead {
    pub fn new(vocab: usize, dim: usize, rows: Vec<f32>) -> Result<Self, ShortlistError> {
        if vocab == 0 || dim == 0 || vocab > MAX_LEN || dim > MAX_LEN {
            return Err(ShortlistError::Shape(format!("a head of [{vocab}, {dim}]: both sides must be in 1..={MAX_LEN}")));
        }
        if rows.len() != vocab * dim {
            return Err(ShortlistError::Shape(format!("{} values for a head of [{vocab}, {dim}]", rows.len())));
        }
        if rows.par_iter().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        // Adding 0 makes one zero of the two, which weigh the same.
        let digests = rows.par_chunks_exact(dim).map(|row| row.iter().fold(0, |so_far, &v| digest(so_far, (v + 0.0).to_bits() as u64))).collect();
        Ok(ExactHead { vocab, dim, rows, digests })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Vocabulary row `row`.
    pub fn row(&self, row: usize) -> &[f32] {
        &self.rows[row * self.dim..(row + 1) * self.dim]
    }

    /// All rows, row-major.
    pub fn values(&self) -> &[f32] {
        &self.rows
    }

    /// A digest of the values of `rows`, in their order and wherever they stand in the head: what a screen
    /// remembers of the rows it was built from ([`crate::screen::Screen::check_source`]).
    pub fn digest(&self, rows: Range<usize>) -> u64 {
        self.digests[rows].iter().fold(0, |so_far, &row| digest(so_far, row))
    }

    /// The `f64` sum a logit is the cast of; `h` is [`widen`] of the final hidden vector.
    pub fn sum(&self, row: usize, h: &[f64]) -> f64 {
        dot(self.row(row), h)
    }

    /// The exact logit of one vocabulary row.
    pub fn logit(&self, row: usize, h: &[f64]) -> f32 {
        self.sum(row, h) as f32
    }

    /// The exact logits of every vocabulary row: the full-vocabulary pass.
    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        self.logits_wide(&widen(h))
    }

    /// The full-vocabulary pass on a hidden vector that is already widened.
    pub fn logits_wide(&self, h: &[f64]) -> Vec<f32> {
        self.rows.par_chunks_exact(self.dim).map(|row| dot(row, h) as f32).collect()
    }

    /// The exact logits of `rows`, in their order.
    pub fn rescore(&self, rows: &[u32], h: &[f64]) -> Vec<f32> {
        rows.par_iter().with_min_len(64).map(|&row| self.logit(row as usize, h)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rescored_row_has_the_logit_of_the_full_pass() {
        let (vocab, dim) = (50, 19);
        let rows: Vec<f32> = (0..vocab * dim).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 333.0).collect();
        let head = ExactHead::new(vocab, dim, rows).unwrap();
        let h: Vec<f32> = (0..dim).map(|k| (k as f32 * 0.37).sin()).collect();
        let full = head.logits(&h);
        let wide = widen(&h);
        let ids: Vec<u32> = (0..vocab as u32).rev().collect();
        let some = head.rescore(&ids, &wide);
        for (&id, &logit) in ids.iter().zip(&some) {
            assert_eq!(logit.to_bits(), full[id as usize].to_bits());
            assert_eq!(head.logit(id as usize, &wide).to_bits(), logit.to_bits());
        }
        assert_eq!((head.vocab(), head.dim(), head.row(3).len(), head.values().len()), (vocab, dim, dim, vocab * dim));
    }

    #[test]
    fn a_digest_changes_with_every_value_and_with_the_order_of_the_rows() {
        let (vocab, dim) = (12, 9);
        let rows: Vec<f32> = (0..vocab * dim).map(|i| (i as f32 * 0.73).sin()).collect();
        let head = ExactHead::new(vocab, dim, rows.clone()).unwrap();
        let whole = head.digest(0..vocab);
        for at in 0..vocab * dim {
            // The smallest change there is, and a change of sign.
            for changed in [f32::from_bits(rows[at].to_bits() ^ 1), -rows[at]].into_iter().filter(|&v| v != rows[at]) {
                let mut other = rows.clone();
                other[at] = changed;
                let other = ExactHead::new(vocab, dim, other).unwrap();
                assert_ne!(other.digest(0..vocab), whole, "value {at}");
                let row = at / dim;
                assert_ne!(other.digest(row..row + 1), head.digest(row..row + 1));
                assert_eq!((other.digest(0..row), other.digest(row + 1..vocab)), (head.digest(0..row), head.digest(row + 1..vocab)));
            }
        }
        // The same rows elsewhere have the same digest, in another order they do not.
        let moved = ExactHead::new(4, dim, rows[3 * dim..7 * dim].to_vec()).unwrap();
        assert_eq!(moved.digest(0..4), head.digest(3..7));
        let swapped: Vec<f32> = [&rows[dim..2 * dim], &rows[..dim]].concat();
        assert_ne!(ExactHead::new(2, dim, swapped).unwrap().digest(0..2), head.digest(0..2));
        // Zeros of either sign give the same logits: they are one value here as they are to `==`.
        let (plus, minus) = (ExactHead::new(1, 2, vec![0.0, 1.0]).unwrap(), ExactHead::new(1, 2, vec![-0.0, 1.0]).unwrap());
        assert!(plus == minus && plus.digest(0..1) == minus.digest(0..1));
    }

    #[test]
    fn heads_that_cannot_be_bounded_are_refused() {
        assert!(matches!(ExactHead::new(0, 4, vec![]), Err(ShortlistError::Shape(_))));
        assert!(matches!(ExactHead::new(2, 4, vec![0.0; 7]), Err(ShortlistError::Shape(_))));
        assert!(matches!(ExactHead::new(1, 2, vec![0.0, f32::NAN]), Err(ShortlistError::NonFinite)));
        assert!(matches!(ExactHead::new(1, 2, vec![0.0, f32::INFINITY]), Err(ShortlistError::NonFinite)));
        assert!(ExactHead::new(MAX_LEN + 1, 1, vec![0.0; MAX_LEN + 1]).is_err());
    }
}

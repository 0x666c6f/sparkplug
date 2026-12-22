//! The exact LM head: the matrix whose logits the two-stage head has to reproduce.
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
        Ok(ExactHead { vocab, dim, rows })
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
    fn heads_that_cannot_be_bounded_are_refused() {
        assert!(matches!(ExactHead::new(0, 4, vec![]), Err(ShortlistError::Shape(_))));
        assert!(matches!(ExactHead::new(2, 4, vec![0.0; 7]), Err(ShortlistError::Shape(_))));
        assert!(matches!(ExactHead::new(1, 2, vec![0.0, f32::NAN]), Err(ShortlistError::NonFinite)));
        assert!(matches!(ExactHead::new(1, 2, vec![0.0, f32::INFINITY]), Err(ShortlistError::NonFinite)));
        assert!(ExactHead::new(MAX_LEN + 1, 1, vec![0.0; MAX_LEN + 1]).is_err());
    }
}

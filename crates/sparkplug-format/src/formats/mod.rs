//! Tensor format transforms (WEIGHT_FORMAT.md §6): quantizers, tile packers, expert importers.
pub mod fp8;
pub mod int4;
pub mod mxfp4;
pub mod mxfp8;
pub mod nvfp4;
pub mod packed_int4;
pub mod q2;
pub mod raw;
pub mod w25;

use sparkplug_core::layouts::{frag_col, frag_row};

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

/// For each (k-step word, element) of a 16×16 sub-tile: the (row, column-in-sub-tile) pair.
/// Shared by the INT4 and MXFP8 packers (§6.2).
#[inline]
pub(crate) fn frag(l: usize, e: usize) -> (usize, usize) {
    (frag_row(l, e), frag_col(l, e))
}

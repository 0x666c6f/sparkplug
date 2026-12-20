//! Tensor format transforms (WEIGHT_FORMAT.md §6): quantizers, tile packers, expert importers.
pub mod int4;
pub mod mxfp4;
pub mod mxfp8;
pub mod q2;
pub mod raw;
pub mod w25;

use sparkplug_core::layouts::{frag_col, frag_row};

/// For each (k-step word, element) of a 16×16 sub-tile: the (row, column-in-sub-tile) pair.
/// Shared by the INT4 and MXFP8 packers (§6.2).
#[inline]
pub(crate) fn frag(l: usize, e: usize) -> (usize, usize) {
    (frag_row(l, e), frag_col(l, e))
}

//! The operation Qwen4's draft layer needs of its own: a head over the rows a list names.
use crate::backend::{Dev, SpkWeight};

/// K13 `draft_head`: the best of the tokens a list names, and no other score.
///
/// `out[r] = ids[i]` of the largest `head[ids[i]] · x[r]`; of equal products the first in the list. The
/// rows are read where they lie in the model's own head: a draft head is a list, not a second tensor.
///
/// A product that is not a number loses to every other, and if there is no other, the list's first
/// token is the draft. So a draft is a token whatever the rows hold. Verification refuses a bad one,
/// and nothing the draft layer computes is a fault of the step.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkDraftHeadArgs {
    /// `RAW_BF16` `[vocab, d]`.
    pub head: SpkWeight,
    /// u32 `[count]`, each less than `vocab`; NULL: every row of the head, in order.
    pub ids: Dev,
    /// `[rows, d]`.
    pub x: Dev,
    /// u32 `[rows]`.
    pub out: Dev,
    pub rows: u32,
    pub count: u32,
    pub elem: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<SpkDraftHeadArgs>() == 88 + 3 * 8 + 4 * 4);

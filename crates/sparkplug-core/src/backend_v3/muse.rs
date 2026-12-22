//! What Muse-Glimmer's INT4 release and its DFlash-2 drafter need beyond the operations of the parent
//! module (docs/MUSE_W7.md §3 and §5): the codes of the release in families that exist (K01, K03, K13),
//! an attention that is not causal (K16), and **K19**, the other operations of a draft block. And K15 and
//! K16 for layers whose K and V a slot keeps in a ring (§6).
//!
//! Every row here is BF16. A product of two BF16 values is exact in FP32, so in the operations whose
//! order of additions is given, a fused multiply-add is no other result than a product and a sum.
use super::{SpkAttendV3Args, SpkQkvArgs, SpkRowsAt};
use crate::backend::{Dev, SpkWeight};

/// K01 from a table of packed INT4 rows.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkEmbedPackedArgs {
    /// `PACKED_INT4G256` `[vocab, d]`, a row to a tile ([`crate::layouts::packed_int4`]).
    pub table: SpkWeight,
    pub ctl: Dev,
    /// u32 `[rows]`; NULL: `ctl->window_ids`.
    pub ids: Dev,
    /// `[rows, branches, d]`: a token's embedding in each of its streams.
    pub streams: Dev,
    pub rows: u32,
    pub branches: u32,
    /// 1: `bf16(w · factor)`, with the factor the row ends with. 0: the weights `w` themselves.
    pub normed: u32,
    /// Rows from this one on have the token `fill`, and `ids` is not read for them. 0: there are none.
    pub fill_from: u32,
    pub fill: u32,
    pub reserved: u32,
}

/// K16 for a draft block. A row attends to the positions before the block that are less than `window`
/// before its own, and to all rows of the block, those after it included.
///
/// Scores and output are K16's, and so are the KV rows, in which `layer` of `layers` counts layers of
/// this many KV heads: a drafter's K and V stand behind the target's in the rows of one arena.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkAttendBlockArgs {
    pub at: SpkRowsAt,
    /// `[rows, stride]`: the q heads, normalised and rotated, come first in a row.
    pub q: Dev,
    /// `[rows, q_heads · head_dim]`.
    pub out: Dev,
    pub stride: u32,
    /// 0: no limit.
    pub window: u32,
    pub layer: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub reserved: u32,
}

/// K19 `copy_rows`: the first `width` elements of each row of `src`, into the rows of `dst`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkCopyRowsArgs {
    /// `[rows, src_stride]`.
    pub src: Dev,
    /// `[rows, dst_stride]`. What follows the first `width` elements of a row is not touched.
    pub dst: Dev,
    pub rows: u32,
    pub width: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
}

/// K19 `grouped_conv`: a convolution over the rows of a block, each with a kernel of its own.
///
/// ```text
/// y[r][i] = (((0 + base[0][i]·x[r][i]) + dyn[r][0][g]·x[r][i]) + base[1][i]·x[r−1][i]) + dyn[r][1][g]·x[r−1][i] …
/// out[r][i] = bf16(y[r][i] + add[r][i])                    g = i / (d_model / groups)
/// ```
///
/// for `taps` rows back; before row 0 there is nothing to add. The sums are FP32, in this order.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGroupedConvArgs {
    /// `[rows, d_model]`.
    pub x: Dev,
    /// `dyn`, `[rows, dyn_stride]`: a row begins with its `[taps, groups]`.
    pub dynamic: Dev,
    /// `[taps, d_model]`.
    pub base: Dev,
    /// `[rows, d_model]`; NULL: nothing.
    pub add: Dev,
    /// `[rows, d_model]`. It may be `add`, and not `x`.
    pub out: Dev,
    pub rows: u32,
    pub taps: u32,
    pub d_model: u32,
    pub groups: u32,
    pub dyn_stride: u32,
    pub reserved: u32,
}

/// K19 `select_drafts`: the drafts of a block, one after the other.
///
/// The candidates of row `r` are the `top_k` tokens of its largest logits. The token before it is the
/// draft of row `r − 1`, for row 0 `ctl->window_ids[0]`, and the draft is the candidate `c` of the
/// largest
///
/// ```text
/// logits[r][c] + Σ_i before[token before][i] · hidden[r][i] · after[c][i]
/// ```
///
/// (FP32, `i` ascending), of equal ones the lower id. It goes to `ctl->window_ids[1 + r]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkSelectDraftsArgs {
    pub ctl: Dev,
    /// f32 `[rows, vocab]`.
    pub logits: Dev,
    /// `[rows, rank]`.
    pub hidden: Dev,
    /// `RAW_BF16` `[vocab, rank]`, both.
    pub before: Dev,
    pub after: Dev,
    pub rows: u32,
    pub vocab: u32,
    pub rank: u32,
    pub top_k: u32,
}

/// K15 and K16 on K and V that a slot keeps in a ring: the launch `args`, but the KV row of position `p` is
/// row `p % ring_rows` of the first entry of the slot's ring (`SpkSlotView::ring`), and not a row of
/// `kv_rows[0]`. Everything else in `args` means what it means there, `layer` and `layers` in a row of the
/// ring.
///
/// A ring is for layers that look back less far than it is long. A row stays until the token `ring_rows`
/// after it takes its place, so a launch of `rows` rows with a window needs `rows + window − 1` of them.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkInRing<A> {
    pub args: A,
    pub ring_rows: u32,
    pub reserved: u32,
}

const _: () = {
    use std::mem::size_of;
    assert!(size_of::<SpkInRing<SpkQkvArgs>>() == 128 + 8);
    assert!(size_of::<SpkInRing<SpkAttendV3Args>>() == 136 + 8);
    assert!(size_of::<SpkInRing<SpkAttendBlockArgs>>() == 104 + 8);
    assert!(size_of::<SpkEmbedPackedArgs>() == 88 + 3 * 8 + 6 * 4);
    assert!(size_of::<SpkAttendBlockArgs>() == 56 + 2 * 8 + 8 * 4);
    assert!(size_of::<SpkCopyRowsArgs>() == 2 * 8 + 4 * 4);
    assert!(size_of::<SpkGroupedConvArgs>() == 5 * 8 + 6 * 4);
    assert!(size_of::<SpkSelectDraftsArgs>() == 5 * 8 + 4 * 4);
};

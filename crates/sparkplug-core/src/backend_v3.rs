//! What Qwen4 MoE and Muse-Glimmer need beyond K01–K16, as kernel calls: [`V3Call`], launched with
//! [`Backend::launch_v3`] (docs/ADRs/ADR-014-muse-qwen4.md §5).
//!
//! An operation is a family that exists with arguments it does not have yet (K01, K03, K13, K15,
//! K16), or belongs to one of three new families: **K17**, the linear recurrence of Gated DeltaNet,
//! **K18**, gated attention over the groups an index picks and the other operations of Qwen4's block,
//! and **K19**, those of a drafter that proposes a block of tokens at once.
//! The 14 families of the C ABI and the dense families are untouched. A backend answers for each
//! operation by itself ([`Backend::supports_v3`]): a device can gain them one at a time, and an engine
//! says which ones it lacks when it opens (`ModelArch::needs_v3`).
//!
//! **Only the reference backend has them** ([`crate::reference::v3`]).
//!
//! Addresses, NULL and `reserved` fields are as in [`crate::backend`]; the structs are not in the C
//! header. "Factors" are the weights of a norm, `RAW_F32` as the release stores them.
//!
//! Muse-Glimmer's INT4 release and its drafter have their operations in [`muse`].
use std::fmt;

use crate::backend::{Backend, Dev, SpkResidNormArgs, SpkWeight};
use crate::error::BackendError;
use crate::weights::TensorFormat;

pub mod muse;
mod qwen4;

pub use muse::*;
pub use qwen4::SpkDraftHeadArgs;

/// The format of a launch's rows, and of what it keeps of them in the slot (`elem`).
///
/// It also says how the reference kernels add up. BF16 rows are a device's, and their sums are taken
/// as in the other reference kernels, in FP32 and in the order of the elements. FP32 rows are the
/// reference model's (`sparkplug_models::qwen4`), and so are their sums: in FP64, rounded once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Elem {
    Bf16 = TensorFormat::RawBf16 as u32,
    F32 = TensorFormat::RawF32 as u32,
}

impl Elem {
    pub fn from_u32(v: u32) -> Option<Elem> {
        [Elem::Bf16, Elem::F32].into_iter().find(|e| *e as u32 == v)
    }

    pub const fn bytes(self) -> u64 {
        match self {
            Elem::Bf16 => 2,
            Elem::F32 => 4,
        }
    }
}

/// Where a launch's rows stand in the active slot, for the operations that read or write it.
///
/// Row `r` is the token at position `p0 + r`: `p0` is `start_position`, plus `ctl->position` when
/// `from_ctl` is set.
///
/// Recurrent state lives in the entries of the slot's ring, of `SpkSlotView::recurrent_bytes` each.
/// An operation owns the part of every entry that begins at its offset. The entries are used as K09
/// and K10 use them:
///
/// - a decode step (`from_ctl != 0`) starts from entry `ctl->ring_base` and leaves the state after
///   row `r` in entry `(ctl->ring_base + 1 + r) % ring_entries`;
/// - a prefill pass starts from entry `ring_in` and leaves the state after its last row in entry
///   `ring_out`. Of the positions of the 64-token grid it reaches, it also leaves those whose bit is
///   set in the bitmap (`crate::arch::GridBitmap`) in the records at `checkpoint_out`, one after
///   another.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkRowsAt {
    pub ctl: Dev,
    pub slot: Dev,
    pub start_position: u64,
    /// 16 bytes; NULL: no checkpoints.
    pub checkpoint_bitmap: Dev,
    pub checkpoint_out: Dev,
    pub rows: u32,
    pub from_ctl: u32,
    pub ring_in: u32,
    pub ring_out: u32,
}

/// K01 with a stream count.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkEmbedStreamsArgs {
    /// `RAW_BF16` `[vocab, d]`; or rows of a launch before, `RAW_F32` too: then this is a gather.
    pub table: SpkWeight,
    pub ctl: Dev,
    /// u32 `[rows]`; NULL: `ctl->window_ids`.
    pub ids: Dev,
    /// `[rows, branches, d]`: a token's embedding in each of its streams.
    pub streams: Dev,
    pub rows: u32,
    pub branches: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// `y = W·x`, `[rows, n]`.
pub const SPK_V3_EPI_NONE: u32 = 0;
/// The first product of a gated residual's mix, `[rows, n]`: `silu(W·x / B)` in the first `rank`
/// elements, and in those after them the gains `2σ(W·x / B)`.
pub const SPK_V3_EPI_MIX_IN: u32 = 1;
/// The second one, `[rows, n / B]`: `y[i] = Σ_b σ(W·x)[B·i + b] · add[b][i] / B`, the streams in
/// order. `add` is `[rows, B, n / B]`, the streams the mix read ([`SpkStreamMixArgs::out`]).
pub const SPK_V3_EPI_MIX_OUT: u32 = 2;
/// Both halves of a SwiGLU from one matrix, `[rows, n / 2]`: `y[i] = silu(W·x)[i] · (W·x)[n/2 + i]`.
pub const SPK_V3_EPI_SWIGLU: u32 = 3;
/// `y = add ⊙ σ(W·x)`, `[rows, n]`; `y` may be `add`.
pub const SPK_V3_EPI_GATE: u32 = 4;

/// K03 / K04 with rows in either format and the epilogues `SPK_V3_EPI_*`. Without an epilogue, on
/// BF16 rows, it is K03.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkLinearV3Args {
    /// `RAW_BF16` or `INT4G32_T16`, `[n, k]`; with [`V3Op::LinearPacked`] `PACKED_INT4G256`, too.
    pub w: SpkWeight,
    /// The first `k` elements of each row are read.
    pub x: Dev,
    pub y: Dev,
    pub add: Dev,
    pub epilogue: u32,
    pub rows: u32,
    /// `B` of the mixes.
    pub branches: u32,
    pub rank: u32,
    pub elem: u32,
    /// Elements from one row of `x` to the next. 0: `k`. The rows of `MIX_IN` end with gains that
    /// `MIX_OUT` steps over.
    pub x_stride: u32,
}

/// K13's full head for rows in either format, and the softcap `cap · tanh(z · multiplier / cap)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkHeadV3Args {
    /// `RAW_BF16` or `INT4G32_T16`, `[vocab, d]`; with [`V3Op::HeadPacked`] `PACKED_INT4G256`, too.
    /// `dev == 0`: `logits` holds the products already, from K13, and only the softcap is left to do.
    pub head: SpkWeight,
    /// `[rows, d]`.
    pub x: Dev,
    /// f32 `[rows, vocab]`.
    pub logits: Dev,
    /// Gets `CTL_NUMERIC_FAULT` when a product is not finite. NULL: nobody asks.
    pub ctl: Dev,
    pub multiplier: f32,
    /// 0: no softcap. A logit that is not finite stays what it is: the softcap would make a number
    /// of an infinity, and hide the fault.
    pub cap: f32,
    pub rows: u32,
    pub vocab: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// Each q and k head over its RMS, `x / √(mean(x²) + ε)`, times its factors; the q heads times
/// `q_scale`, too.
pub const SPK_V3_QKV_NORM: u32 = 1;
/// RoPE on the q and k heads, as K15 has it: element `i` turns with `i + head_dim / 2`.
pub const SPK_V3_QKV_ROTATE: u32 = 2;
/// K and V into the slot's KV rows.
pub const SPK_V3_QKV_APPEND: u32 = 4;

/// K15 with the norm before the rotation, on rows in either format. `ops` are done in the order of
/// their numbers, in one launch, and `qkv` is updated in place.
///
/// The slot's KV rows are K15's, one packed row per position in `SpkSlotView::kv_rows[0]`: for each
/// of `layers` layers K, then V, of `kv_heads · head_dim` elements each.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkQkvArgs {
    /// With `SPK_V3_QKV_NORM` alone only `at.rows` is read.
    pub at: SpkRowsAt,
    /// `[rows, stride]`: the q heads, the k heads, the v heads. What follows them is not touched.
    pub qkv: Dev,
    /// f32 `[head_dim / 2]`. A frequency of zero is no rotation: NoPE is a table of zeros.
    pub inv_freq: Dev,
    /// Factors `[head_dim]` that the q heads share; NULL: none.
    pub q_weight: Dev,
    pub k_weight: Dev,
    pub eps: f32,
    pub q_scale: f32,
    pub ops: u32,
    pub stride: u32,
    pub layer: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub elem: u32,
}

/// K16 over the positions a rule leaves: a sliding window, or the groups an index picked.
///
/// Scores are `q · k / √head_dim`, and q head `h` reads KV head `h · kv_heads / q_heads`. On BF16
/// rows, with neither a window nor groups, it is K16.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkAttendV3Args {
    pub at: SpkRowsAt,
    /// `[rows, stride]`: the q heads, normalised and rotated, come first in a row.
    pub q: Dev,
    /// `[rows, stride]`: a gate for each element of the output, `out ⊙ σ(gate)`; NULL: none.
    pub gate: Dev,
    /// `[rows, q_heads · head_dim]`.
    pub out: Dev,
    /// The parents of a draft tree, as [`crate::backend::SpkGqaKvArgs::tree`]; NULL: a chain.
    pub tree: Dev,
    /// u32 `[rows, group_cap]`, what [`SpkGroupIndexArgs::groups`] says: a row attends to the
    /// positions of its groups and to all those after the last complete group. NULL: no index.
    pub groups: Dev,
    pub stride: u32,
    /// Without groups: a row attends to this many positions of its own context, its own included.
    /// 0: to all of them.
    pub window: u32,
    pub group: u32,
    pub group_cap: u32,
    pub layer: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub elem: u32,
}

pub const SPK_V3_GATE_SIGMOID: u32 = 0;
pub const SPK_V3_GATE_SILU: u32 = 1;

/// K17 `gated_delta`: Gated DeltaNet, one token after another. With `c` the SiLU of a causal
/// convolution over q, k and v, and per value head `h`, whose key head is `h · key_heads /
/// value_heads`:
///
/// ```text
/// k̂, q̂ = k / √(Σk² + 10⁻⁶), q / √(Σq² + 10⁻⁶)          of c
/// S   ← exp(−e^A · softplus(D·x + dt)) · S
/// S   ← S + σ(E·x) · (v − S·k̂) ⊗ k̂
/// out = rms_norm(S·q̂ / √key_dim) · norm ⊙ gate(z)
/// ```
///
/// Its part of a ring entry: S, f32 `[value_heads, value_dim, key_dim]`, at `state_offset`; and at
/// `window_offset` the q, k and v of the last `taps − 1` tokens before the convolution, the oldest
/// first.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGatedDeltaArgs {
    pub at: SpkRowsAt,
    /// `[rows, 2 · key_heads · key_dim + 2 · value_heads · value_dim]`: q, k, v, and the gate z.
    pub u: Dev,
    /// `[rows, d_model]`: what `u` is a product of.
    pub x: Dev,
    /// `[rows, value_heads · value_dim]`.
    pub out: Dev,
    /// BF16 `[2 · value_heads, d_model]`: the rows of D, then those of E.
    pub decay_beta: Dev,
    /// BF16 `[2 · key_heads · key_dim + value_heads · value_dim, taps]`, the oldest token's tap first.
    pub conv: Dev,
    /// BF16 `[2, value_heads]`: A, then dt.
    pub decay_params: Dev,
    /// BF16 `[value_dim]`, which the heads share.
    pub norm: Dev,
    pub state_offset: u64,
    pub window_offset: u64,
    pub eps: f32,
    /// `SPK_V3_GATE_*`.
    pub gate: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub taps: u32,
    pub d_model: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// `streams[b] += gains[b] · update`.
pub const SPK_V3_MIX_WRITE: u32 = 1;
/// `out[b] = rms_norm(streams[b]) · weight[b]`.
pub const SPK_V3_MIX_NORM: u32 = 2;

/// K18 `stream_mix`: what a gated residual does to its streams, besides two products (K03). The
/// output of one sublayer goes in and the norm of the next one's input comes out, in one launch.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkStreamMixArgs {
    /// `[rows, branches, d_model]`, updated in place.
    pub streams: Dev,
    /// `[rows, d_model]`.
    pub update: Dev,
    /// `[rows, gain_stride]`, of which a row's first `branches` elements are read: the end of the rows
    /// of `SPK_V3_EPI_MIX_IN`. NULL: the update goes into every stream as it is.
    pub gains: Dev,
    /// Factors `[branches, d_model]`.
    pub weight: Dev,
    /// `[rows, branches, d_model]`.
    pub out: Dev,
    pub eps: f32,
    pub ops: u32,
    pub rows: u32,
    pub branches: u32,
    pub d_model: u32,
    pub gain_stride: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// K18 `group_index`: which tokens a row of a Qwen Sparse Attention block attends to.
///
/// Every `group` consecutive tokens share a key, `rotate(rms_norm(mean of their k) · weight)`, turned
/// to the position of the first. The row that completes a group writes its key into the slot, at
/// `index_keys[0]`, `[groups, layers, dim]`, and sees it. A row scores each complete group,
/// `Σ_heads max(rotate(rms_norm(q) · weight) · key, 0) / √dim`, and picks the best; of equal scores
/// the older group.
///
/// Its part of a ring entry, at `ring_offset`: the k of the tokens after the last complete group,
/// `[group − 1, dim]`, zeros where there is none.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGroupIndexArgs {
    pub at: SpkRowsAt,
    /// `[rows, (heads + 1) · dim]`: the q heads, then k.
    pub qk: Dev,
    /// Factors `[2, dim]`: of the q heads, which share them, then of the keys.
    pub weight: Dev,
    /// f32 `[dim / 2]`.
    pub inv_freq: Dev,
    /// u32 `[rows, group_cap]`: the groups a row at position `p` picks, `min((p + 1) / group,
    /// group_cap)` of them, in ascending order; `u32::MAX` after them.
    pub groups: Dev,
    pub ring_offset: u64,
    pub eps: f32,
    pub layer: u32,
    pub layers: u32,
    pub heads: u32,
    pub dim: u32,
    pub group: u32,
    pub group_cap: u32,
    pub elem: u32,
}

/// K18 `route`: the experts of a row, and the shares of a MoE's parts.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkRouteV3Args {
    /// `RAW_BF16` `[experts + 1, d]`. The last row is the shared expert's gate and no candidate.
    pub gate: SpkWeight,
    /// `[rows, d]`.
    pub x: Dev,
    /// u32 `[rows, top_k]`: the experts of the largest products, the largest first; of equal ones the
    /// lower id.
    pub ids: Dev,
    /// f32 `[rows, top_k + 1]`: the softmax over those products alone, then `σ` of the last row's.
    pub weights: Dev,
    pub rows: u32,
    pub top_k: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// K18 `experts`: `out = share · shared + Σ weight · expert(x)` over a row's routes, the first one
/// first, with `expert(x) = W2 · (silu(G·x) ⊙ (U·x))`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkExpertsV3Args {
    /// A record per expert every `stride_bytes`, `n` hidden elements by `k` of the model, in the codes of a
    /// release (`FP8B128`, `NVFP4`) or in `RAW_BF16`: G, U and W2 one after another, row by row.
    pub experts: SpkWeight,
    /// `[rows, k]`.
    pub x: Dev,
    /// `[rows, k]`: the shared expert's output.
    pub shared: Dev,
    /// What [`SpkRouteV3Args`] left.
    pub ids: Dev,
    pub weights: Dev,
    /// `[rows, k]`.
    pub out: Dev,
    pub rows: u32,
    pub top_k: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// The longest n-gram, and the most heads, whose hash fits [`SpkNgramRowsArgs`].
pub const SPK_V3_NGRAM_MAX_N: usize = 4;
pub const SPK_V3_NGRAM_MAX_HEADS: usize = 16;

/// K18 `ngram_rows`: which rows of the n-gram table stand for the n-grams that end in a token.
///
/// `h₂ = t·m₀ ⊕ t₋₁·m₁`, `h₃ = h₂ ⊕ t₋₂·m₂` and so on up to `max_n`, in u64. Each length has
/// `heads_per_n` heads, in order, and head `i` takes row `h % head_rows[i] + head_offsets[i]`. N-grams
/// do not reach across an end of text: before one, and before the start, all tokens are `eos`.
///
/// Its part of a ring entry, at `ring_offset`: the `max_n − 1` tokens before the next one, u32, the
/// last first, each XOR `eos`. So a cold slot's zeros are the start of a text.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkNgramRowsArgs {
    pub at: SpkRowsAt,
    /// u32 `[rows]`; NULL: `ctl->window_ids`.
    pub ids: Dev,
    /// u64 `[rows, (max_n − 1) · heads_per_n]`.
    pub out: Dev,
    pub ring_offset: u64,
    pub multipliers: [u64; SPK_V3_NGRAM_MAX_N],
    pub head_rows: [u64; SPK_V3_NGRAM_MAX_HEADS],
    pub head_offsets: [u64; SPK_V3_NGRAM_MAX_HEADS],
    pub max_n: u32,
    pub heads_per_n: u32,
    pub eos: u32,
    pub reserved: u32,
}

/// K18 `ngram_gather`: rows of the n-gram table, side by side.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkNgramGatherArgs {
    /// `RAW_E4M3` `[n, k]`, its scale in `aux`. It may lie in memory that is only mapped.
    pub table: SpkWeight,
    /// u64 `[rows, heads]`.
    pub index: Dev,
    /// `[rows, heads · k]`.
    pub out: Dev,
    pub rows: u32,
    pub heads: u32,
    pub elem: u32,
    pub reserved: u32,
}

/// K18 `ngram_mix`: what the n-gram layer adds to the streams. Per stream `b`, with `h_b` the stream
/// and `norm` an RMS norm with its row of `weight`:
///
/// ```text
/// a_b = norm(key_b) · norm(h_b) / √d
/// y_b = σ(sign(a_b) · √max(|a_b|, 10⁻⁶)) · value                σ(0) where a_b is 0
/// h_b += y_b + silu(conv(norm(y)))_b                            depthwise, `dilation` tokens apart
/// ```
///
/// Its part of a ring entry, at `ring_offset`: `norm(y)`, all streams, of the last
/// `(taps − 1) · dilation` tokens, the oldest first.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkNgramMixArgs {
    pub at: SpkRowsAt,
    /// `[rows, (branches + 1) · d_model]`: a key per stream, then the value they share.
    pub kv: Dev,
    /// `[rows, branches, d_model]`, updated in place.
    pub streams: Dev,
    /// Factors `[3, branches, d_model]`: of the keys, of the streams, of the convolution's input.
    pub weight: Dev,
    /// BF16 `[branches · d_model, taps]`, the oldest token's tap first.
    pub conv: Dev,
    pub ring_offset: u64,
    pub eps: f32,
    pub branches: u32,
    pub d_model: u32,
    pub taps: u32,
    pub dilation: u32,
    pub elem: u32,
}

// No padding a C compiler would have to guess: every struct ends where its fields do.
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<SpkRowsAt>() == 56);
    assert!(size_of::<SpkEmbedStreamsArgs>() == 88 + 3 * 8 + 4 * 4);
    assert!(size_of::<SpkLinearV3Args>() == 88 + 3 * 8 + 6 * 4);
    assert!(size_of::<SpkHeadV3Args>() == 88 + 3 * 8 + 6 * 4);
    assert!(size_of::<SpkQkvArgs>() == 56 + 4 * 8 + 10 * 4);
    assert!(size_of::<SpkAttendV3Args>() == 56 + 5 * 8 + 10 * 4);
    assert!(size_of::<SpkGatedDeltaArgs>() == 56 + 9 * 8 + 10 * 4);
    assert!(size_of::<SpkStreamMixArgs>() == 5 * 8 + 8 * 4);
    assert!(size_of::<SpkGroupIndexArgs>() == 56 + 5 * 8 + 8 * 4);
    assert!(size_of::<SpkRouteV3Args>() == 88 + 3 * 8 + 4 * 4);
    assert!(size_of::<SpkExpertsV3Args>() == 88 + 5 * 8 + 4 * 4);
    assert!(size_of::<SpkNgramRowsArgs>() == 56 + 3 * 8 + 36 * 8 + 4 * 4);
    assert!(size_of::<SpkNgramGatherArgs>() == 88 + 2 * 8 + 4 * 4);
    assert!(size_of::<SpkNgramMixArgs>() == 56 + 5 * 8 + 6 * 4);
};

/// One thing a backend can do or not: what [`Backend::supports_v3`] answers for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum V3Op {
    EmbedStreams,
    Linear,
    LinearMixIn,
    LinearMixOut,
    LinearSwiGlu,
    LinearGate,
    Head,
    Softcap,
    DraftHead,
    QkNorm,
    QkvAppend,
    AttendWindow,
    GatedDelta,
    AttendGroups,
    GroupIndex,
    StreamMix,
    Route,
    Experts,
    NgramRows,
    NgramGather,
    NgramMix,
    EmbedPacked,
    CenteredNorm,
    /// K03 and K04 on a `PACKED_INT4G256` matrix: with the epilogues of the C ABI in `launch`, and with
    /// those of [`SpkLinearV3Args`] that the backend has.
    LinearPacked,
    /// K13's full head on one.
    HeadPacked,
    AttendBlock,
    CopyRows,
    GroupedConv,
    SelectDrafts,
    /// `QkvAppend`, `AttendWindow` and `AttendBlock` where a slot keeps K and V in a ring ([`SpkInRing`]).
    QkvInRing,
    WindowInRing,
    BlockInRing,
    KeepRing,
}

impl V3Op {
    pub const ALL: [V3Op; 33] = [
        V3Op::EmbedStreams,
        V3Op::Linear,
        V3Op::LinearMixIn,
        V3Op::LinearMixOut,
        V3Op::LinearSwiGlu,
        V3Op::LinearGate,
        V3Op::Head,
        V3Op::Softcap,
        V3Op::DraftHead,
        V3Op::QkNorm,
        V3Op::QkvAppend,
        V3Op::AttendWindow,
        V3Op::GatedDelta,
        V3Op::AttendGroups,
        V3Op::GroupIndex,
        V3Op::StreamMix,
        V3Op::Route,
        V3Op::Experts,
        V3Op::NgramRows,
        V3Op::NgramGather,
        V3Op::NgramMix,
        V3Op::EmbedPacked,
        V3Op::CenteredNorm,
        V3Op::LinearPacked,
        V3Op::HeadPacked,
        V3Op::AttendBlock,
        V3Op::CopyRows,
        V3Op::GroupedConv,
        V3Op::SelectDrafts,
        V3Op::QkvInRing,
        V3Op::WindowInRing,
        V3Op::BlockInRing,
        V3Op::KeepRing,
    ];

    const fn entry(self) -> (&'static str, &'static str) {
        match self {
            V3Op::EmbedStreams => ("K01", "embed_streams"),
            V3Op::Linear => ("K03", "linear"),
            V3Op::LinearMixIn => ("K03", "linear_mix_in"),
            V3Op::LinearMixOut => ("K03", "linear_mix_out"),
            V3Op::LinearSwiGlu => ("K03", "linear_swiglu"),
            V3Op::LinearGate => ("K03", "linear_gate"),
            V3Op::Head => ("K13", "head"),
            V3Op::Softcap => ("K13", "softcap"),
            V3Op::DraftHead => ("K13", "draft_head"),
            V3Op::QkNorm => ("K15", "qk_norm"),
            V3Op::QkvAppend => ("K15", "qkv_append"),
            V3Op::AttendWindow => ("K16", "attend_window"),
            V3Op::GatedDelta => ("K17", "gated_delta"),
            V3Op::AttendGroups => ("K18", "attend_groups"),
            V3Op::GroupIndex => ("K18", "group_index"),
            V3Op::StreamMix => ("K18", "stream_mix"),
            V3Op::Route => ("K18", "route"),
            V3Op::Experts => ("K18", "experts"),
            V3Op::NgramRows => ("K18", "ngram_rows"),
            V3Op::NgramGather => ("K18", "ngram_gather"),
            V3Op::NgramMix => ("K18", "ngram_mix"),
            V3Op::EmbedPacked => ("K01", "embed_packed"),
            V3Op::CenteredNorm => ("K02", "centered_norm"),
            V3Op::LinearPacked => ("K03", "linear_packed"),
            V3Op::HeadPacked => ("K13", "head_packed"),
            V3Op::AttendBlock => ("K16", "attend_block"),
            V3Op::CopyRows => ("K19", "copy_rows"),
            V3Op::GroupedConv => ("K19", "grouped_conv"),
            V3Op::SelectDrafts => ("K19", "select_drafts"),
            V3Op::QkvInRing => ("K15", "qkv_in_ring"),
            V3Op::WindowInRing => ("K16", "window_in_ring"),
            V3Op::BlockInRing => ("K16", "block_in_ring"),
            V3Op::KeepRing => ("K19", "keep_ring"),
        }
    }

    /// The kernel family it belongs to.
    pub const fn family(self) -> &'static str {
        self.entry().0
    }

    pub const fn name(self) -> &'static str {
        self.entry().1
    }
}

/// `qk_norm (K15)`.
impl fmt::Display for V3Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.name(), self.family())
    }
}

/// One launch.
#[derive(Debug, Clone, Copy)]
pub enum V3Call<'a> {
    EmbedStreams(&'a SpkEmbedStreamsArgs),
    Linear(&'a SpkLinearV3Args),
    Head(&'a SpkHeadV3Args),
    DraftHead(&'a SpkDraftHeadArgs),
    Qkv(&'a SpkQkvArgs),
    Attend(&'a SpkAttendV3Args),
    GatedDelta(&'a SpkGatedDeltaArgs),
    GroupIndex(&'a SpkGroupIndexArgs),
    StreamMix(&'a SpkStreamMixArgs),
    Route(&'a SpkRouteV3Args),
    Experts(&'a SpkExpertsV3Args),
    NgramRows(&'a SpkNgramRowsArgs),
    NgramGather(&'a SpkNgramGatherArgs),
    NgramMix(&'a SpkNgramMixArgs),
    EmbedPacked(&'a SpkEmbedPackedArgs),
    /// K02 with a weight that a release keeps around zero: the factors are `1 + weight_a`, a sum in FP32
    /// that is not rounded again. `ops` is `SPK_RN_PLAIN`, or `SPK_RN_READ_A` with `SPK_RN_WRITE` or without.
    CenteredNorm(&'a SpkResidNormArgs),
    AttendBlock(&'a SpkAttendBlockArgs),
    CopyRows(&'a SpkCopyRowsArgs),
    GroupedConv(&'a SpkGroupedConvArgs),
    SelectDrafts(&'a SpkSelectDraftsArgs),
    QkvInRing(&'a SpkInRing<SpkQkvArgs>),
    AttendInRing(&'a SpkInRing<SpkAttendV3Args>),
    BlockInRing(&'a SpkInRing<SpkAttendBlockArgs>),
    /// K19 `keep_ring`: the ring of a slot that has one entry, as it is after the rows of a pass, into the
    /// record of every checkpoint that the pass was asked for ([`SpkRowsAt::checkpoint_out`]).
    KeepRing(&'a SpkRowsAt),
}

impl V3Call<'_> {
    /// The operation these arguments ask for.
    pub fn op(&self) -> V3Op {
        match self {
            V3Call::EmbedStreams(_) => V3Op::EmbedStreams,
            V3Call::Linear(a) => match a.epilogue {
                SPK_V3_EPI_MIX_IN => V3Op::LinearMixIn,
                SPK_V3_EPI_MIX_OUT => V3Op::LinearMixOut,
                SPK_V3_EPI_SWIGLU => V3Op::LinearSwiGlu,
                SPK_V3_EPI_GATE => V3Op::LinearGate,
                _ => V3Op::Linear,
            },
            V3Call::Head(a) if a.head.dev == 0 => V3Op::Softcap,
            V3Call::Head(_) => V3Op::Head,
            V3Call::DraftHead(_) => V3Op::DraftHead,
            V3Call::Qkv(a) if a.ops == SPK_V3_QKV_NORM => V3Op::QkNorm,
            V3Call::Qkv(_) => V3Op::QkvAppend,
            V3Call::Attend(a) if a.groups == 0 => V3Op::AttendWindow,
            V3Call::Attend(_) => V3Op::AttendGroups,
            V3Call::GatedDelta(_) => V3Op::GatedDelta,
            V3Call::GroupIndex(_) => V3Op::GroupIndex,
            V3Call::StreamMix(_) => V3Op::StreamMix,
            V3Call::Route(_) => V3Op::Route,
            V3Call::Experts(_) => V3Op::Experts,
            V3Call::NgramRows(_) => V3Op::NgramRows,
            V3Call::NgramGather(_) => V3Op::NgramGather,
            V3Call::NgramMix(_) => V3Op::NgramMix,
            V3Call::EmbedPacked(_) => V3Op::EmbedPacked,
            V3Call::CenteredNorm(_) => V3Op::CenteredNorm,
            V3Call::AttendBlock(_) => V3Op::AttendBlock,
            V3Call::CopyRows(_) => V3Op::CopyRows,
            V3Call::GroupedConv(_) => V3Op::GroupedConv,
            V3Call::SelectDrafts(_) => V3Op::SelectDrafts,
            V3Call::QkvInRing(_) => V3Op::QkvInRing,
            V3Call::AttendInRing(_) => V3Op::WindowInRing,
            V3Call::BlockInRing(_) => V3Op::BlockInRing,
            V3Call::KeepRing(_) => V3Op::KeepRing,
        }
    }
}

/// One launch with its arguments, as a graph keeps it.
#[derive(Debug, Clone)]
pub enum OwnedV3 {
    EmbedStreams(SpkEmbedStreamsArgs),
    Linear(SpkLinearV3Args),
    Head(SpkHeadV3Args),
    DraftHead(SpkDraftHeadArgs),
    Qkv(SpkQkvArgs),
    Attend(SpkAttendV3Args),
    GatedDelta(SpkGatedDeltaArgs),
    GroupIndex(SpkGroupIndexArgs),
    StreamMix(SpkStreamMixArgs),
    Route(SpkRouteV3Args),
    Experts(SpkExpertsV3Args),
    /// Twice as long as the others: the constants of the hash are in it.
    NgramRows(Box<SpkNgramRowsArgs>),
    NgramGather(SpkNgramGatherArgs),
    NgramMix(SpkNgramMixArgs),
    EmbedPacked(SpkEmbedPackedArgs),
    CenteredNorm(SpkResidNormArgs),
    AttendBlock(SpkAttendBlockArgs),
    CopyRows(SpkCopyRowsArgs),
    GroupedConv(SpkGroupedConvArgs),
    SelectDrafts(SpkSelectDraftsArgs),
    QkvInRing(SpkInRing<SpkQkvArgs>),
    AttendInRing(SpkInRing<SpkAttendV3Args>),
    BlockInRing(SpkInRing<SpkAttendBlockArgs>),
    KeepRing(SpkRowsAt),
}

impl From<&V3Call<'_>> for OwnedV3 {
    fn from(call: &V3Call<'_>) -> OwnedV3 {
        match *call {
            V3Call::EmbedStreams(a) => OwnedV3::EmbedStreams(*a),
            V3Call::Linear(a) => OwnedV3::Linear(*a),
            V3Call::Head(a) => OwnedV3::Head(*a),
            V3Call::DraftHead(a) => OwnedV3::DraftHead(*a),
            V3Call::Qkv(a) => OwnedV3::Qkv(*a),
            V3Call::Attend(a) => OwnedV3::Attend(*a),
            V3Call::GatedDelta(a) => OwnedV3::GatedDelta(*a),
            V3Call::GroupIndex(a) => OwnedV3::GroupIndex(*a),
            V3Call::StreamMix(a) => OwnedV3::StreamMix(*a),
            V3Call::Route(a) => OwnedV3::Route(*a),
            V3Call::Experts(a) => OwnedV3::Experts(*a),
            V3Call::NgramRows(a) => OwnedV3::NgramRows(Box::new(*a)),
            V3Call::NgramGather(a) => OwnedV3::NgramGather(*a),
            V3Call::NgramMix(a) => OwnedV3::NgramMix(*a),
            V3Call::EmbedPacked(a) => OwnedV3::EmbedPacked(*a),
            V3Call::CenteredNorm(a) => OwnedV3::CenteredNorm(*a),
            V3Call::AttendBlock(a) => OwnedV3::AttendBlock(*a),
            V3Call::CopyRows(a) => OwnedV3::CopyRows(*a),
            V3Call::GroupedConv(a) => OwnedV3::GroupedConv(*a),
            V3Call::SelectDrafts(a) => OwnedV3::SelectDrafts(*a),
            V3Call::QkvInRing(a) => OwnedV3::QkvInRing(*a),
            V3Call::AttendInRing(a) => OwnedV3::AttendInRing(*a),
            V3Call::BlockInRing(a) => OwnedV3::BlockInRing(*a),
            V3Call::KeepRing(a) => OwnedV3::KeepRing(*a),
        }
    }
}

impl OwnedV3 {
    pub fn as_call(&self) -> V3Call<'_> {
        match self {
            OwnedV3::EmbedStreams(a) => V3Call::EmbedStreams(a),
            OwnedV3::Linear(a) => V3Call::Linear(a),
            OwnedV3::Head(a) => V3Call::Head(a),
            OwnedV3::DraftHead(a) => V3Call::DraftHead(a),
            OwnedV3::Qkv(a) => V3Call::Qkv(a),
            OwnedV3::Attend(a) => V3Call::Attend(a),
            OwnedV3::GatedDelta(a) => V3Call::GatedDelta(a),
            OwnedV3::GroupIndex(a) => V3Call::GroupIndex(a),
            OwnedV3::StreamMix(a) => V3Call::StreamMix(a),
            OwnedV3::Route(a) => V3Call::Route(a),
            OwnedV3::Experts(a) => V3Call::Experts(a),
            OwnedV3::NgramRows(a) => V3Call::NgramRows(a),
            OwnedV3::NgramGather(a) => V3Call::NgramGather(a),
            OwnedV3::NgramMix(a) => V3Call::NgramMix(a),
            OwnedV3::EmbedPacked(a) => V3Call::EmbedPacked(a),
            OwnedV3::CenteredNorm(a) => V3Call::CenteredNorm(a),
            OwnedV3::AttendBlock(a) => V3Call::AttendBlock(a),
            OwnedV3::CopyRows(a) => V3Call::CopyRows(a),
            OwnedV3::GroupedConv(a) => V3Call::GroupedConv(a),
            OwnedV3::SelectDrafts(a) => V3Call::SelectDrafts(a),
            OwnedV3::QkvInRing(a) => V3Call::QkvInRing(a),
            OwnedV3::AttendInRing(a) => V3Call::AttendInRing(a),
            OwnedV3::BlockInRing(a) => V3Call::BlockInRing(a),
            OwnedV3::KeepRing(a) => V3Call::KeepRing(a),
        }
    }
}

impl dyn Backend + '_ {
    /// Refuses a program on a backend that lacks some of its operations, by the names of all of them:
    /// asked before its first launch, it leaves nothing half run.
    pub fn require_v3(&self, ops: &[V3Op]) -> Result<(), BackendError> {
        let missing: Vec<String> = ops.iter().filter(|op| !self.supports_v3(**op)).map(V3Op::to_string).collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(BackendError::Unsupported(format!("{} on {}: run it on the reference backend", missing.join(", "), self.caps().name)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn operations_have_names_of_their_own_and_a_family() {
        assert_eq!(V3Op::ALL.iter().collect::<BTreeSet<_>>().len(), V3Op::ALL.len());
        assert_eq!(V3Op::ALL.iter().map(|o| o.name()).collect::<BTreeSet<_>>().len(), V3Op::ALL.len());
        let of = |family: &str| V3Op::ALL.iter().filter(|o| o.family() == family).map(|o| o.name()).collect::<Vec<_>>();
        assert_eq!(of("K13"), ["head", "softcap", "draft_head", "head_packed"]);
        assert_eq!(of("K17"), ["gated_delta"]);
        assert_eq!(of("K18"), ["attend_groups", "group_index", "stream_mix", "route", "experts", "ngram_rows", "ngram_gather", "ngram_mix"]);
        assert_eq!(of("K19"), ["copy_rows", "grouped_conv", "select_drafts", "keep_ring"]);
        assert_eq!(V3Op::QkNorm.to_string(), "qk_norm (K15)");
    }

    /// The operation is in the arguments: a backend that has K03's gate need not have its mixes.
    #[test]
    fn a_call_is_the_operation_its_arguments_ask_for() {
        let linear = |epilogue| V3Call::Linear(&SpkLinearV3Args { epilogue, ..Default::default() }).op();
        assert_eq!((0..5).map(linear).collect::<Vec<_>>(), [V3Op::Linear, V3Op::LinearMixIn, V3Op::LinearMixOut, V3Op::LinearSwiGlu, V3Op::LinearGate]);
        let there = SpkWeight { dev: 8, ..Default::default() };
        assert_eq!(V3Call::Head(&SpkHeadV3Args::default()).op(), V3Op::Softcap);
        assert_eq!(V3Call::Head(&SpkHeadV3Args { head: there, ..Default::default() }).op(), V3Op::Head);
        let qkv = |ops| V3Call::Qkv(&SpkQkvArgs { ops, ..Default::default() }).op();
        assert_eq!((qkv(SPK_V3_QKV_NORM), qkv(7)), (V3Op::QkNorm, V3Op::QkvAppend));
        let attend = |groups| V3Call::Attend(&SpkAttendV3Args { groups, ..Default::default() }).op();
        assert_eq!((attend(0), attend(8)), (V3Op::AttendWindow, V3Op::AttendGroups));
    }

    #[test]
    fn row_formats_are_tensor_formats() {
        assert_eq!([Elem::from_u32(1), Elem::from_u32(2), Elem::from_u32(3), Elem::from_u32(0)], [Some(Elem::Bf16), Some(Elem::F32), None, None]);
        assert_eq!((Elem::Bf16.bytes(), Elem::F32.bytes()), (2, 4));
    }
}

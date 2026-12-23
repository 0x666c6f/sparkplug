//! The tensors of a Qwen4 MoE artifact (WEIGHT_FORMAT.md §4.6), in one of three recipes. All keep the
//! routed experts and the n-gram table in the codes of a release.
//!
//! - `fp8` is the FP8 release: every matrix in its BF16, and the norms' factors `1 + w` in FP32, in which
//!   the model computes them. Nothing is quantized here.
//! - `nvfp4` is NVIDIA's, in the same way. The draft layer's experts are BF16 in it, and stay so.
//! - `int4-fp8` quantizes the linears to INT4 here, and rounds the factors to BF16.
//!
//! Some rows are arranged otherwise than in the checkpoint, so that kernels which exist can read them
//! (ADR-014 §5.3):
//!
//! - the second matrix of a gated residual has its rows by element instead of by stream
//!   ([`Rows::MixOut`]);
//! - the rows of the q and k heads, and the elements of their norms, are in the order in which a head
//!   that turns in part turns as a whole one does ([`Rows::Turning`]);
//! - in INT4, both matrices of a gated residual fill whole tiles and groups ([`Rows::MixIn`]).
use sparkplug_core::layouts::partial_rotation_order;
use sparkplug_core::weights::{TensorFormat, TensorRole as R, LAYER_GLOBAL};
use sparkplug_core::RecipeId;

use super::config::{Config, Mixer, Ngram};
use super::inventory::{DRAFT, LANGUAGE};
use super::{ngram_scale, ngram_table, Form, Weights};
use crate::convert::inventory::{q2_screen, Builder, Dims, Planned, SecKey, Src};
use crate::convert::safetensors::Checkpoint;
use crate::formats::raw;
use crate::FormatError;

/// How a tensor of the artifact is made of the model's parameters ([`Weights::read`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Stored {
    /// Their names. Their rows are stacked.
    pub parts: Vec<String>,
    /// Values in a row of theirs. A row of the tensor may be longer: zeros follow. With one value a
    /// row, the elements are what is arranged, whatever the shape.
    pub width: usize,
    pub rows: Rows,
}

/// Which row of its parameters a row of a tensor is.
#[derive(Debug, Clone, PartialEq)]
pub enum Rows {
    /// The one with its number.
    Same,
    /// What a gated residual reads the streams with, in tiles. The `rank` rows of its first matrix,
    /// zeros up to [`whole_rank`], then a row per stream for the gains, which so begin a tile, and
    /// zeros.
    MixIn { rank: usize },
    /// Row `branches · i + s` is element `i` of stream `s`; the parameter has one stream after another.
    MixOut { branches: usize, dim: usize },
    /// The first `heads` heads have their rows in this `order` ([`partial_rotation_order`]). The rows
    /// after them keep their numbers.
    Turning { heads: usize, order: Vec<usize> },
}

/// The low rank of a gated residual as INT4 stores it: whole groups of 32. The rest is zeros.
pub fn whole_rank(rank: u64) -> u64 {
    rank.next_multiple_of(32)
}

impl Stored {
    /// The row of the parameters, `have` in all, that row `row` of the tensor is; `None` is zeros.
    fn source(&self, row: usize, have: usize) -> Option<usize> {
        let r = match &self.rows {
            Rows::Same => row,
            Rows::MixIn { rank } if row < *rank => row,
            Rows::MixIn { rank } => row.checked_sub(whole_rank(*rank as u64) as usize)? + rank,
            Rows::MixOut { branches, dim } => row % branches * dim + row / branches,
            Rows::Turning { heads, order } if row < heads * order.len() => row / order.len() * order.len() + order[row % order.len()],
            Rows::Turning { .. } => row,
        };
        (r < have).then_some(r)
    }

    /// The parameters, for a tensor of `n` rows. All of their rows have a place in it.
    pub(in crate::convert) fn read(&self, weights: &Weights, n: usize) -> Result<Vec<f32>, FormatError> {
        let mut w = vec![];
        for p in &self.parts {
            w.extend(weights.read(p)?);
        }
        let have = w.len() / self.width;
        let placed = (0..n).filter(|&r| self.source(r, have).is_some()).count();
        if w.len() % self.width != 0 || placed != have {
            return Err(FormatError::Inventory(format!(
                "{}: {} values, of which {placed} rows of {} have a place",
                self.parts.join(", "),
                w.len(),
                self.width
            )));
        }
        Ok(w)
    }

    /// The bytes of a tensor of floats, `shape`, and how far the worst of them is from its source.
    pub(in crate::convert) fn raw(&self, weights: &Weights, format: TensorFormat, shape: &[u32]) -> Result<(Vec<u8>, f32), FormatError> {
        let values: usize = shape.iter().map(|&n| n as usize).product();
        let k = if self.width == 1 { 1 } else { shape[shape.len() - 1] as usize };
        let w = self.arrange(&self.read(weights, values / k)?, 0..values / k, k);
        match format {
            TensorFormat::RawF32 => Ok((raw::f32_bytes(&w), 0.0)),
            TensorFormat::RawBf16 => Ok(raw::rounded_bf16(w.into_iter().map(f64::from))),
            other => Err(FormatError::Invalid(format!("{}: {} is no format of floats", self.parts.join(", "), other.name()))),
        }
    }

    /// The rows `rows` of the tensor, `k` values each, given its parameters.
    pub(in crate::convert) fn arrange(&self, w: &[f32], rows: impl IntoIterator<Item = usize>, k: usize) -> Vec<f32> {
        let mut out = vec![];
        for row in rows {
            let end = out.len() + k;
            if let Some(r) = self.source(row, w.len() / self.width) {
                out.extend_from_slice(&w[r * self.width..][..self.width]);
            }
            out.resize(end, 0.0);
        }
        out
    }
}

/// A block, or what stands beside the blocks: how the artifact and the parameters name its parts.
struct Place {
    /// Before the name of a tensor.
    name: String,
    /// Before the name of a parameter.
    param: String,
    layer: u16,
    sec: SecKey,
}

impl Place {
    fn params(&self, names: &[&str]) -> Vec<String> {
        names.iter().map(|p| format!("{}{p}", self.param)).collect()
    }
}

struct List<'a> {
    b: Builder<'a>,
    dims: &'a Dims,
    c: &'a Config,
    /// The release whose codes these are.
    form: Form,
    /// The linears become INT4 (`int4-fp8`); otherwise nothing is quantized.
    int4: bool,
    /// The tokens the draft layer drafts, so many of the vocabulary; `None`: all of them.
    shortlist: Option<u64>,
}

impl List<'_> {
    /// A matrix `[n, k]` from the parameters `params`, whose rows are as long, but for those of the
    /// second matrix of a mix: they have the model's rank, and in INT4 the tensor's is a whole one.
    fn matrix(&mut self, at: &Place, name: &str, role: R, [n, k]: [u64; 2], params: &[&str], rows: Rows) -> Result<(), FormatError> {
        let width = if let Rows::MixOut { .. } = rows { self.c.rank } else { k };
        let src = Src::Qwen4(Stored { parts: at.params(params), width: width as usize, rows });
        let name = format!("{}{name}", at.name);
        if self.int4 {
            return self.b.int4(name, role, at.layer, at.sec, n, k, src);
        }
        self.b.bf16(name, role, at.layer, at.sec, &[n, k], src);
        Ok(())
    }

    /// Values that are BF16 in the checkpoint and stay so, from the parameters `params`, one after
    /// another.
    fn bf16(&mut self, at: &Place, name: &str, role: R, shape: &[u64], params: &[&str]) {
        let src = Src::Qwen4(Stored { parts: at.params(params), width: 1, rows: Rows::Same });
        self.b.bf16(format!("{}{name}", at.name), role, at.layer, at.sec, shape, src);
    }

    /// The factors of norms, `1 + w`: in FP32, as the model computes them, or rounded to BF16.
    fn norm(&mut self, at: &Place, name: &str, role: R, shape: &[u64], params: &[&str], rows: Rows) {
        let src = Src::Qwen4(Stored { parts: at.params(params), width: 1, rows });
        let format = if self.int4 { TensorFormat::RawBf16 } else { TensorFormat::RawF32 };
        self.b.floats(format!("{}{name}", at.name), role, at.layer, at.sec, format, shape, src);
    }

    /// A gated residual: its norm, and the matrices that mix the streams.
    fn residual(&mut self, at: &Place, roles: [R; 3], gains: bool) -> Result<(), FormatError> {
        let c = self.c;
        let streams = c.branches * c.dim;
        let gain_rows = if gains { c.branches } else { 0 };
        let (rows, rank, by_rank) = if self.int4 {
            let rank = whole_rank(c.rank);
            ((rank + gain_rows).next_multiple_of(16), rank, Rows::MixIn { rank: c.rank as usize })
        } else {
            (c.rank + gain_rows, c.rank, Rows::Same)
        };
        self.norm(at, "norm", roles[0], &[streams], &["norm"], Rows::Same);
        self.matrix(at, "mix_in", roles[1], [rows, streams], &["mix_in"], by_rank)?;
        let by_element = Rows::MixOut { branches: c.branches as usize, dim: c.dim as usize };
        self.matrix(at, "mix_out", roles[2], [streams, rank], &["mix_out"], by_element)
    }

    fn block(&mut self, at: &Place, mixer: Mixer) -> Result<(), FormatError> {
        let c = self.c;
        let within = |name: &str, param: &str| Place { name: format!("{}{name}", at.name), param: format!("{}{param}", at.param), ..*at };
        self.residual(&within("mixer_", "mixer_residual."), [R::ResidMixerNorm, R::ResidMixerMixIn, R::ResidMixerMixOut], true)?;
        match mixer {
            Mixer::DeltaNet => self.delta_net(&within("gdp.", "delta_net."))?,
            Mixer::SparseAttention => self.sparse_attention(&within("attn.", "sparse_attention."))?,
        }
        self.residual(&within("ffn_", "ffn_residual."), [R::ResidFfnNorm, R::ResidFfnMixIn, R::ResidFfnMixOut], true)?;
        let (at, d, hidden) = (within("moe.", "moe."), c.dim, c.moe.shared_hidden);
        self.bf16(&at, "gate", R::MoeGate, &[c.moe.experts + 1, d], &["router", "shared_gate"]);
        self.matrix(&at, "shared.w1", R::MoeSharedW1, [2 * hidden, d], &["shared_in"], Rows::Same)?;
        self.matrix(&at, "shared.w2", R::MoeSharedW2, [d, hidden], &["shared_out"], Rows::Same)
    }

    fn delta_net(&mut self, at: &Place) -> Result<(), FormatError> {
        let (d, n) = (self.c.dim, &self.c.delta_net);
        let (k, v) = (n.key_heads * n.key_dim, n.value_heads * n.value_dim);
        self.matrix(at, "wqkv_gate", R::GdpWqkvGate, [2 * k + 2 * v, d], &["input"], Rows::Same)?;
        self.bf16(at, "decay_beta", R::GdpDecayBeta, &[2 * n.value_heads, d], &["decay_beta"]);
        self.bf16(at, "conv1d", R::GdpConv, &[2 * k + v, n.conv], &["conv"]);
        self.bf16(at, "decay", R::GdpDecayParams, &[2, n.value_heads], &["decay"]);
        // The one norm whose factor is what the checkpoint has.
        self.bf16(at, "o_norm", R::GdpOnorm, &[n.value_dim], &["norm"]);
        self.matrix(at, "o_proj", R::GdpOproj, [d, v], &["output"], Rows::Same)
    }

    fn sparse_attention(&mut self, at: &Place) -> Result<(), FormatError> {
        let (d, a) = (self.c.dim, &self.c.attention);
        let turning = |heads: u64, dim: u64| Rows::Turning { heads: heads as usize, order: partial_rotation_order(dim as usize, a.rotary_dim as usize) };
        let (q, kv) = (a.q_heads * a.head_dim, a.kv_heads * a.head_dim);
        // The q heads and the k heads turn; the v heads and the gate do not.
        self.matrix(at, "qkv", R::AttnQkv, [2 * q + 2 * kv, d], &["input"], turning(a.q_heads + a.kv_heads, a.head_dim))?;
        self.matrix(at, "o_proj", R::AttnOproj, [d, q], &["output"], Rows::Same)?;
        self.norm(at, "qk_norm", R::AttnQkNorm, &[2, a.head_dim], &["q_norm", "k_norm"], turning(2, a.head_dim));
        self.matrix(at, "index.qk", R::AttnIdxQk, [(a.index_heads + 1) * a.index_dim, d], &["index.input"], turning(a.index_heads + 1, a.index_dim))?;
        self.norm(at, "index.norm", R::AttnIdxNorm, &[2, a.index_dim], &["index.q_norm", "index.k_norm"], turning(2, a.index_dim));
        Ok(())
    }

    fn ngram(&mut self, n: &Ngram) -> Result<(), FormatError> {
        let (d, streams) = (self.c.dim, self.c.branches * self.c.dim);
        let at = Place { name: format!("blk.{}.ngram.", n.block), param: format!("blocks.{}.ngram.", n.block), layer: n.block as u16, sec: SecKey::Trunk };
        self.matrix(&at, "proj", R::NgramProj, [streams + d, n.embed_dim], &["input"], Rows::Same)?;
        self.norm(&at, "norms", R::NgramNorms, &[3, streams], &["key_norm", "query_norm", "conv_norm"], Rows::Same);
        self.bf16(&at, "conv", R::NgramConv, &[streams, n.conv], &["conv"]);
        let parts = (0..n.parts).map(|i| format!("{}.shard_{i}.weight", ngram_table(n))).collect();
        let shape = [n.table_rows, n.head_dim()];
        let bytes = n.table_rows * n.head_dim();
        let mut t = Builder::base(format!("{}table", at.name), R::NgramTable, at.layer, TensorFormat::RawE4M3, &shape, SecKey::Ngram, bytes, Src::Raw(parts));
        t.stride = n.head_dim();
        // Without the checkpoint the scale is not known, and nobody asks for it.
        t.aux = self.b.ckpt.map_or(Ok(0), |ckpt| ngram_scale(ckpt, n).map(|s| s.to_bits() as u64))?;
        self.b.push(t);
        Ok(())
    }

    /// The draft layer: a block of its own, the projections before it, and the last mix after it.
    fn draft(&mut self) -> Result<(), FormatError> {
        let (d, streams) = (self.c.dim, self.c.branches * self.c.dim);
        let layer = self.c.mixers.len() as u16;
        let place = |name: &str, param: &str| Place { name: name.into(), param: param.into(), layer, sec: SecKey::Mtp };
        let at = place("mtp.", "draft.");
        self.matrix(&at, "proj", R::DraftProj, [2 * d, d], &["embed_proj", "hidden_proj"], Rows::Same)?;
        self.norm(&at, "norms", R::DraftNorms, &[d + streams], &["embed_norm", "hidden_norm"], Rows::Same);
        self.block(&place("mtp.", "draft.blocks.0."), Mixer::SparseAttention)?;
        self.residual(&place("mtp.final.", "draft.final_residual."), [R::FinalNorm, R::FinalMixIn, R::FinalMixOut], false)?;
        // The rows of the head they name are not stored again: in BF16 each has whole pages to itself.
        if let Some(rows) = self.shortlist {
            let mut t = Builder::base("mtp.shortlist_ids".into(), R::MtpShortlistIds, layer, TensorFormat::RawU32, &[rows], at.sec, rows * 4, Src::Shortlist);
            t.stride = rows * 4;
            self.b.push(t);
        }
        self.experts("mtp.moe.experts".into(), layer, at.sec, &format!("{DRAFT}.layers.0"), self.form.experts(true))
    }

    fn experts(&mut self, name: String, layer: u16, sec: SecKey, block: &str, form: Form) -> Result<(), FormatError> {
        let (m, src) = (&self.c.moe, Src::Experts(form, format!("{block}.mlp.experts")));
        let format = match form {
            Form::Bf16 => {
                self.b.bf16(name, R::MoeExperts, layer, sec, &[m.experts, 3 * m.hidden, self.c.dim], src);
                return Ok(());
            }
            Form::Fp8 => TensorFormat::Fp8B128,
            Form::Nvfp4 => TensorFormat::Nvfp4,
        };
        self.b.experts(name, layer, sec, self.dims, format, src)
    }
}

/// The tensor list of a Qwen4 MoE artifact. A checkpoint's own tensors were checked when its
/// parameters were read ([`super::convertible`]); here it gives the scale of the n-gram table.
pub(in crate::convert) fn tensors(
    dims: &Dims,
    c: &Config,
    recipe: RecipeId,
    shortlist_rows: Option<u64>,
    ckpt: Option<&Checkpoint>,
) -> Result<Vec<Planned>, FormatError> {
    let keeps = match recipe {
        RecipeId::FP8 | RecipeId::INT4_FP8 => Some(Form::Fp8),
        RecipeId::NVFP4 => Some(Form::Nvfp4),
        _ => None,
    };
    // A recipe keeps the codes of one release. Nothing here makes those of the other.
    let released = ckpt.map(Form::of);
    let Some(form) = keeps.filter(|form| released.is_none_or(|r| r == *form)) else {
        let its = match released {
            Some(Form::Nvfp4) => "nvfp4",
            Some(_) => "fp8, or int4-fp8",
            None => "fp8, nvfp4 or int4-fp8",
        };
        return Err(FormatError::Unsupported(format!("recipe {} on a Qwen4 MoE checkpoint (its recipe is {its})", recipe.name())));
    };
    if let Some(rows) = shortlist_rows.filter(|rows| !c.draft || !(1..=c.vocab).contains(rows)) {
        let why = if c.draft { format!("of the {} in the vocabulary", c.vocab) } else { "for a model without a draft layer: it does not apply".into() };
        return Err(FormatError::Inventory(format!("a shortlist of {rows} tokens {why}")));
    }
    let mut l = List { b: Builder { out: vec![], ckpt }, dims, c, form, int4: recipe == RecipeId::INT4_FP8, shortlist: shortlist_rows };
    for (i, &mixer) in c.mixers.iter().enumerate() {
        l.block(&Place { name: format!("blk.{i}."), param: format!("blocks.{i}."), layer: i as u16, sec: SecKey::Trunk }, mixer)?;
    }
    c.ngram.as_ref().map_or(Ok(()), |n| l.ngram(n))?;
    let last = Place { name: "final.".into(), param: "final_residual.".into(), layer: LAYER_GLOBAL, sec: SecKey::Trunk };
    l.residual(&last, [R::FinalNorm, R::FinalMixIn, R::FinalMixOut], false)?;
    l.b.rope_table(c.rope_table())?;
    let (head, tensors) = ("head.lm".into(), vec!["lm_head.weight".into()]);
    if l.int4 {
        l.b.int4(head, R::HeadInt4, LAYER_GLOBAL, SecKey::Head, c.vocab, c.dim, Src::Int4(tensors))?;
        q2_screen(&mut l.b, c.vocab, c.dim)?;
    } else {
        // No screen: it is made of the head's INT4 codes.
        l.b.raw(head, R::HeadInt4, LAYER_GLOBAL, SecKey::Head, &[c.vocab, c.dim], tensors)?;
    }
    let embed = vec![format!("{LANGUAGE}.embed_tokens.weight")];
    l.b.raw("embed.tok".into(), R::EmbedTok, LAYER_GLOBAL, SecKey::Embed, &[c.vocab, c.dim], embed)?;
    if c.draft {
        l.draft()?;
    }
    for i in 0..c.mixers.len() as u16 {
        l.experts(format!("blk.{i}.moe.experts"), i, SecKey::Experts(i), &format!("{LANGUAGE}.layers.{i}"), form)?;
    }
    Ok(l.b.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed(rows: Rows, n: usize, have: usize) -> Vec<Option<usize>> {
        let s = Stored { parts: vec![], width: 1, rows };
        (0..n).map(|r| s.source(r, have)).collect()
    }

    #[test]
    fn a_mix_fills_whole_tiles_and_its_gains_begin_one() {
        // Rank 16 and four streams: rows 16 to 31 are zeros, the gains are rows 32 to 35 of 48.
        let rows = placed(Rows::MixIn { rank: 16 }, 48, 20);
        assert_eq!(rows[..16], (0..16).map(Some).collect::<Vec<_>>());
        assert_eq!(rows[16..32], [None; 16]);
        assert_eq!(rows[32..36], [16, 17, 18, 19].map(Some));
        assert_eq!(rows[36..], [None; 12]);
        // The released rank is whole already.
        let rows = placed(Rows::MixIn { rank: 256 }, 272, 260);
        assert_eq!(rows[..260], (0..260).map(Some).collect::<Vec<_>>());
        assert_eq!(rows[260..], [None; 12]);
    }

    #[test]
    fn a_mix_weighs_the_streams_of_an_element_in_neighbouring_rows() {
        // Three streams of two elements: the parameter has 0 1 | 2 3 | 4 5.
        assert_eq!(placed(Rows::MixOut { branches: 3, dim: 2 }, 6, 6), [0, 2, 4, 1, 3, 5].map(Some));
    }

    #[test]
    fn the_rows_of_turning_heads_move_within_their_head() {
        let order = partial_rotation_order(8, 4);
        let rows = placed(Rows::Turning { heads: 2, order }, 24, 24);
        assert_eq!(rows[..8], [0, 1, 4, 5, 2, 3, 6, 7].map(Some));
        assert_eq!(rows[8..16], [8, 9, 12, 13, 10, 11, 14, 15].map(Some));
        assert_eq!(rows[16..], (16..24).map(Some).collect::<Vec<_>>());
    }

    #[test]
    fn a_row_is_filled_up_with_zeros() {
        let s = Stored { parts: vec![], width: 2, rows: Rows::MixIn { rank: 1 } };
        let w = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(s.arrange(&w, [0, 1, 32, 33], 3), [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    }
}

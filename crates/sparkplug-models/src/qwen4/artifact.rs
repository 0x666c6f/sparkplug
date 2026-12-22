//! A Qwen4 MoE artifact (WEIGHT_FORMAT.md §4.6) as the reference reads it: each parameter by the name
//! [`Model::load`] and [`DraftLayer::load`] ask for, out of the tensor that holds it, and the rows of
//! the n-gram table straight from the mapping.
//!
//! The artifact arranges some parameters for kernels that exist: matrices filled up to whole tiles,
//! the weights of a mix by element, the rows of a head that turns in part (ADR-014 §5.3). Here they
//! come back in the order of the checkpoint. The values are the artifact's: a linear is what its INT4
//! codes say, which is what a kernel would compute with, and not what the checkpoint said.
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{BlockIdx, RecipeId};
use sparkplug_core::layouts::{fp8_expert_decode, int4_decode, int4_stride, partial_rotation_order, ExpertGeom};
use sparkplug_core::numerics::{bf16_slice_to_f32, e4m3_to_f32};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole as R, TensorView, WeightStore};

use super::{Config, DraftLayer, Model, NgramTable};

pub struct Artifact<'a> {
    store: &'a dyn WeightStore,
    pub config: Config,
}

/// The block a tensor belongs to; `None` for the model's own.
type Layer = Option<BlockIdx>;

/// `None` for a name that is no parameter's.
type Found = Result<Option<Vec<f32>>, ArchError>;

impl<'a> Artifact<'a> {
    pub fn open(store: &'a dyn WeightStore) -> Result<Artifact<'a>, ArchError> {
        let (arch, recipe) = (store.arch_id(), store.recipe());
        if !arch.is_qwen4() || recipe != RecipeId::INT4_FP8 {
            return Err(ArchError::Unsupported(format!("not a Qwen4 MoE artifact ({}, recipe {})", arch.name(), recipe.name())));
        }
        let params = store.metadata(MetaKind::Params).ok_or_else(|| ArchError::MissingTensor("the artifact has no parameters".into()))?;
        let config = Config::from_params(params)?;
        if config.arch != arch {
            return Err(ArchError::BadShape(format!("params.json: {}, in an artifact of {}", config.arch.name(), arch.name())));
        }
        Ok(Artifact { store, config })
    }

    /// The reference over this artifact. It holds the weights in FP32: those of the released model,
    /// its draft layer included, take 144 GB.
    pub fn model(&self) -> Result<Model, ArchError> {
        Model::load(self.config.clone(), &mut |name| self.read(name))
    }

    pub fn draft_layer(&self) -> Result<DraftLayer, ArchError> {
        DraftLayer::load(&self.config, &mut |name| self.read(name))
    }

    /// The parameter `name` in FP32, in the rows and the order of the checkpoint
    /// (`sparkplug_format::convert::qwen4::Source::read`).
    pub fn read(&self, name: &str) -> Result<Vec<f32>, ArchError> {
        // What belongs to the draft layer carries the number after the last block's.
        let draft = self.config.mixers.len() as BlockIdx;
        let found = if let Some(rest) = name.strip_prefix("draft.") {
            match rest.strip_prefix("blocks.0.") {
                Some(rest) => self.block(rest, draft),
                None => self.draft(rest, draft),
            }
        } else if let Some((block, rest)) = name.strip_prefix("blocks.").and_then(|r| r.split_once('.')) {
            block.parse().ok().filter(|b| *b < draft).map_or(Ok(None), |b| self.block(rest, b))
        } else {
            self.beside(name)
        };
        found?.ok_or_else(|| ArchError::MissingTensor(format!("{name}: no parameter of this model")))
    }

    fn beside(&self, name: &str) -> Found {
        let c = &self.config;
        match name.split_once('.') {
            Some(("final_residual", part)) => self.last_mix(part, None),
            None if name == "embed" => self.bf16(R::EmbedTok, None, &[c.vocab, c.dim]).map(Some),
            None if name == "head" => self.int4(R::HeadInt4, None, [c.vocab, c.dim]).map(Some),
            _ => Ok(None),
        }
    }

    fn block(&self, name: &str, block: BlockIdx) -> Found {
        let at = Some(block);
        match name.split_once('.') {
            Some(("mixer_residual", part)) => self.residual(part, at, [R::ResidMixerNorm, R::ResidMixerMixIn, R::ResidMixerMixOut], true),
            Some(("ffn_residual", part)) => self.residual(part, at, [R::ResidFfnNorm, R::ResidFfnMixIn, R::ResidFfnMixOut], true),
            Some(("delta_net", part)) => self.delta_net(part, at),
            Some(("sparse_attention", part)) => self.sparse_attention(part, at),
            Some(("moe", part)) => self.moe(part, at),
            Some(("ngram", part)) => self.ngram(part, at),
            _ => Ok(None),
        }
    }

    fn draft(&self, name: &str, draft: BlockIdx) -> Found {
        let (d, at) = (self.config.dim, Some(draft));
        let proj = || self.int4(R::DraftProj, at, [2 * d, d]);
        let norms = || self.bf16(R::DraftNorms, at, &[(1 + self.config.branches) * d]);
        Ok(Some(match name {
            "embed_proj" => proj()?[..d * d].to_vec(),
            "hidden_proj" => proj()?[d * d..].to_vec(),
            "embed_norm" => norms()?[..d].to_vec(),
            "hidden_norm" => norms()?[d..].to_vec(),
            _ => return name.strip_prefix("final_residual.").map_or(Ok(None), |part| self.last_mix(part, at)),
        }))
    }

    fn last_mix(&self, name: &str, at: Layer) -> Found {
        self.residual(name, at, [R::FinalNorm, R::FinalMixIn, R::FinalMixOut], false)
    }

    fn residual(&self, name: &str, at: Layer, [norm, mix_in, mix_out]: [R; 3], gains: bool) -> Found {
        let c = &self.config;
        // The low rank is stored in whole groups of 32: zeros follow the first `c.rank`.
        let (b, streams, rank) = (c.branches, c.branches * c.dim, c.rank.next_multiple_of(32));
        Ok(Some(match name {
            "norm" => self.bf16(norm, at, &[streams])?,
            // The rows of the gains, where there are any, begin a tile.
            "mix_in" if gains => {
                let w = self.int4(mix_in, at, [(rank + b).next_multiple_of(16), streams])?;
                [&w[..c.rank * streams], &w[rank * streams..][..b * streams]].concat()
            }
            "mix_in" => self.int4(mix_in, at, [rank, streams])?[..c.rank * streams].to_vec(),
            // By element, its streams side by side.
            "mix_out" => {
                let w = self.int4(mix_out, at, [streams, rank])?;
                (0..streams).flat_map(|i| w[(i % c.dim * b + i / c.dim) * rank..][..c.rank].iter().copied()).collect()
            }
            _ => return Ok(None),
        }))
    }

    fn delta_net(&self, name: &str, at: Layer) -> Found {
        let (d, n) = (self.config.dim, &self.config.delta_net);
        let (k, v) = (n.key_heads * n.key_dim, n.value_heads * n.value_dim);
        Ok(Some(match name {
            "input" => self.int4(R::GdpWqkvGate, at, [2 * k + 2 * v, d])?,
            "decay_beta" => self.bf16(R::GdpDecayBeta, at, &[2 * n.value_heads, d])?,
            "conv" => self.bf16(R::GdpConv, at, &[2 * k + v, n.conv])?,
            "decay" => self.bf16(R::GdpDecayParams, at, &[2, n.value_heads])?,
            "norm" => self.bf16(R::GdpOnorm, at, &[n.value_dim])?,
            "output" => self.int4(R::GdpOproj, at, [d, v])?,
            _ => return Ok(None),
        }))
    }

    fn sparse_attention(&self, name: &str, at: Layer) -> Found {
        let (d, a, i) = (self.config.dim, &self.config.attention, &self.config.attention.index);
        let (q, kv) = (a.q_heads * a.head_dim, a.kv_heads * a.head_dim);
        // The q heads and the k heads turn, and their norms with them; the v heads and the gate do not.
        let norm = |role: R, dim: usize, row: usize| -> Found {
            let w = unturned(self.bf16(role, at, &[2, dim])?, 1, 2, dim, a.rotary_dim);
            Ok(Some(w[row * dim..][..dim].to_vec()))
        };
        Ok(Some(match name {
            "input" => unturned(self.int4(R::AttnQkv, at, [2 * q + 2 * kv, d])?, d, a.q_heads + a.kv_heads, a.head_dim, a.rotary_dim),
            "output" => self.int4(R::AttnOproj, at, [d, q])?,
            "q_norm" => return norm(R::AttnQkNorm, a.head_dim, 0),
            "k_norm" => return norm(R::AttnQkNorm, a.head_dim, 1),
            "index.input" => unturned(self.int4(R::AttnIdxQk, at, [(i.heads + 1) * i.dim, d])?, d, i.heads + 1, i.dim, a.rotary_dim),
            "index.q_norm" => return norm(R::AttnIdxNorm, i.dim, 0),
            "index.k_norm" => return norm(R::AttnIdxNorm, i.dim, 1),
            _ => return Ok(None),
        }))
    }

    fn moe(&self, name: &str, at: Layer) -> Found {
        let (d, m) = (self.config.dim, &self.config.moe);
        let gate = || self.bf16(R::MoeGate, at, &[m.experts + 1, d]);
        Ok(Some(match name {
            "router" => gate()?[..m.experts * d].to_vec(),
            "shared_gate" => gate()?[m.experts * d..].to_vec(),
            "shared_in" => self.int4(R::MoeSharedW1, at, [2 * m.shared_hidden, d])?,
            "shared_out" => self.int4(R::MoeSharedW2, at, [d, m.shared_hidden])?,
            _ => {
                let Some((expert, side)) = name.strip_prefix("experts.").and_then(|r| r.split_once('.')) else { return Ok(None) };
                let Some(e) = expert.parse().ok().filter(|e: &usize| *e < m.experts) else { return Ok(None) };
                let (w1, w2) = self.expert(e, at)?;
                match side {
                    "in" => w1,
                    "out" => w2,
                    _ => return Ok(None),
                }
            }
        }))
    }

    /// The matrices of one routed expert: the gate and the up projection in one, and the way back.
    fn expert(&self, e: usize, at: Layer) -> Result<(Vec<f32>, Vec<f32>), ArchError> {
        let (d, m) = (self.config.dim, &self.config.moe);
        let g = ExpertGeom { n_mid: m.hidden, k_lat: d };
        let (t, record) = (self.tensor(R::MoeExperts, at, TensorFormat::Fp8B128, &[m.experts, m.hidden, d])?, g.fp8_sub_offsets().1);
        let stride = t.desc.stride_bytes;
        if stride < record || t.desc.bytes != stride * m.experts as u64 {
            return Err(ArchError::BadShape(format!("{}: {} bytes, {stride} an expert of {record}", t.desc.name, t.desc.bytes)));
        }
        Ok(fp8_expert_decode(&t.host[e * stride as usize..], g))
    }

    fn ngram(&self, name: &str, at: Layer) -> Found {
        let (d, Some(n)) = (self.config.dim, &self.config.ngram) else { return Ok(None) };
        let streams = self.config.branches * d;
        let norm = |i: usize| -> Found { Ok(Some(self.bf16(R::NgramNorms, at, &[3, streams])?[i * streams..][..streams].to_vec())) };
        match name {
            "input" => self.int4(R::NgramProj, at, [streams + d, n.embed_dim]).map(Some),
            "key_norm" => norm(0),
            "query_norm" => norm(1),
            "conv_norm" => norm(2),
            "conv" => self.bf16(R::NgramConv, at, &[streams, n.conv]).map(Some),
            _ => Ok(None),
        }
    }

    /// The tensor of a role, which has this format and this shape.
    fn tensor(&self, role: R, at: Layer, format: TensorFormat, shape: &[usize]) -> Result<TensorView<'_>, ArchError> {
        let whose = || format!("{role:?} of {}", at.map_or("the model".into(), |b| format!("block {b}")));
        let t = self.store.tensor(role, at).map_err(|e| ArchError::MissingTensor(format!("{}: {e}", whose())))?;
        let dims = t.desc.dims();
        if t.desc.format() != Some(format) || !dims.iter().map(|&n| n as usize).eq(shape.iter().copied()) {
            let of = t.desc.format().map_or("an unknown format", TensorFormat::name);
            return Err(ArchError::BadShape(format!("{} is {of} {dims:?}, not {} {shape:?}", whose(), format.name())));
        }
        if t.host.len() as u64 != t.desc.bytes {
            return Err(ArchError::Unsupported(format!("{} is not in host memory", whose())));
        }
        Ok(t)
    }

    /// The bytes of a [`Artifact::tensor`] whose shape says how many there are.
    fn bytes(&self, role: R, at: Layer, format: TensorFormat, shape: &[usize], bytes: usize) -> Result<&[u8], ArchError> {
        let t = self.tensor(role, at, format, shape)?;
        if t.host.len() != bytes {
            return Err(ArchError::BadShape(format!("{}: {} bytes, {} {shape:?} takes {bytes}", t.desc.name, t.host.len(), format.name())));
        }
        Ok(t.host)
    }

    fn bf16(&self, role: R, at: Layer, shape: &[usize]) -> Result<Vec<f32>, ArchError> {
        Ok(bf16_slice_to_f32(self.bytes(role, at, TensorFormat::RawBf16, shape, 2 * shape.iter().product::<usize>())?))
    }

    fn int4(&self, role: R, at: Layer, [n, k]: [usize; 2]) -> Result<Vec<f32>, ArchError> {
        if n % 16 != 0 || k % 32 != 0 {
            return Err(ArchError::BadShape(format!("{role:?} [{n}, {k}]: INT4 has tiles of 16 rows and groups of 32 columns")));
        }
        let b = self.bytes(role, at, TensorFormat::Int4G32T16, &[n, k], n / 16 * int4_stride(k as u64) as usize)?;
        Ok(int4_decode(b, n, k).dense())
    }
}

/// Puts the rows, `width` values each, of the first `heads` heads of `dim` rows back in the model's
/// order: the stored row `j` of a head is its element `partial_rotation_order(dim, rotary)[j]`.
fn unturned(stored: Vec<f32>, width: usize, heads: usize, dim: usize, rotary: usize) -> Vec<f32> {
    let order = partial_rotation_order(dim, rotary);
    let mut w = stored.clone();
    for (h, head) in stored.chunks_exact(dim * width).take(heads).enumerate() {
        for (row, element) in head.chunks_exact(width).zip(&order) {
            w[(h * dim + element) * width..][..width].copy_from_slice(row);
        }
    }
    w
}

/// The table of a mapped artifact: E4M3 codes and one scale. A row costs the page it is on.
impl NgramTable for Artifact<'_> {
    fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<(), ArchError> {
        let Some(n) = &self.config.ngram else { return Err(ArchError::Unsupported("the model has no n-gram table".into())) };
        let (dim, count) = (n.head_dim(), n.table_rows as usize);
        let at = Some(n.block as BlockIdx);
        let codes = self.bytes(R::NgramTable, at, TensorFormat::RawE4M3, &[count, dim], count * dim)?;
        let scale = f32::from_bits(self.store.tensor(R::NgramTable, at)?.desc.aux as u32);
        for (&r, out) in rows.iter().zip(out.chunks_exact_mut(dim)) {
            if r >= n.table_rows {
                return Err(ArchError::BadShape(format!("n-gram row {r} is not in the table")));
            }
            out.iter_mut().zip(&codes[r as usize * dim..]).for_each(|(x, &c)| *x = e4m3_to_f32(c) * scale);
        }
        Ok(())
    }
}

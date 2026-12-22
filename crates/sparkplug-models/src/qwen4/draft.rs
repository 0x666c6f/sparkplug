//! The draft layer (`mtp.` in the checkpoint): one more block that guesses the token after next.
//!
//! It reads the target's streams after a token, before the last mix, and the embedding of the token
//! that followed:
//!
//! ```text
//! h_b = W_h · norm(streams)_b + W_e · norm(embed[next])      the first norm is over all streams at once
//! ```
//!
//! then a block with sparse attention and no n-gram layer, a last mix of its own, and the target's
//! head. Its streams stand in for the target's when it drafts another token. It has a KV cache and
//! an index of its own, one position per token drafted from. Its rows are FP32, also beside a [`Model`]
//! whose rows are not.
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::TokenId;

use super::math::{matvec, rms_norm};
use super::{Block, BlockState, Config, GatedResidual, Loader, MixerKind, Model};

const ROWS: Elem = Elem::F32;

pub struct DraftLayer {
    dim: usize,
    eps: f32,
    embed_norm: Vec<f32>,
    embed_proj: Vec<f32>,
    hidden_norm: Vec<f32>,
    hidden_proj: Vec<f32>,
    block: Block,
    last: GatedResidual,
}

impl DraftLayer {
    /// Reads the draft layer of a model that has one, by the names of [`Model::load`] under `draft.`.
    pub fn load(c: &Config, read: &mut dyn FnMut(&str) -> Result<Vec<f32>, ArchError>) -> Result<DraftLayer, ArchError> {
        if !c.draft {
            return Err(ArchError::Unsupported("the model has no draft layer".into()));
        }
        let mut w = Loader { read, prefix: "draft.".into(), rows: ROWS };
        Ok(DraftLayer {
            dim: c.dim,
            eps: c.eps,
            embed_norm: w.get("embed_norm", &[c.dim])?,
            embed_proj: w.get("embed_proj", &[c.dim, c.dim])?,
            hidden_norm: w.get("hidden_norm", &[c.branches * c.dim])?,
            hidden_proj: w.get("hidden_proj", &[c.dim, c.dim])?,
            block: Block::load(c, &mut w.within("blocks.0"), MixerKind::SparseAttention)?,
            last: GatedResidual::load(c, &mut w.within("final_residual"), false)?,
        })
    }

    pub fn start(&self) -> BlockState {
        self.block.start()
    }

    /// The draft layer's streams, given `streams` after a token and the `next` one.
    pub fn step(&self, target: &Model, st: &mut BlockState, streams: &[f32], next: TokenId) -> Result<Vec<f32>, ArchError> {
        let e = matvec(ROWS, &self.embed_proj, &rms_norm(ROWS, target.embedding(next)?, &self.embed_norm, self.dim, self.eps));
        let h = rms_norm(ROWS, streams, &self.hidden_norm, streams.len(), self.eps);
        let mut mixed: Vec<f32> = h.chunks_exact(self.dim).flat_map(|h| matvec(ROWS, &self.hidden_proj, h)).collect();
        mixed.chunks_exact_mut(self.dim).for_each(|h| h.iter_mut().zip(&e).for_each(|(h, e)| *h += e));
        self.block.step(st, &mut mixed);
        Ok(mixed)
    }

    /// The scores of the token after `next`.
    pub fn logits(&self, target: &Model, streams: &[f32]) -> Vec<f32> {
        target.head(&self.last.read(streams).input)
    }
}

//! The n-gram layer (the reference calls it Per-Layer Embedding, PLE): hashed embeddings of the last
//! two and three tokens, added to the streams before one block.
//!
//! **The table is the model's largest tensor and its least read**: 160 million rows of 128 values,
//! 20.5 GB in the released FP8 form, of which a token reads 16. So the rows come from an
//! [`NgramTable`] that the caller provides, and never pass through the weights. Which rows a token
//! needs depends on token ids alone ([`NgramHash::rows`]): they are known when the token is, before
//! its embedding is looked up, and for a whole prompt at once.
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::TokenId;
use sparkplug_core::numerics::{sigmoid, silu};

use super::config::NgramDims;
use super::delta::tap_sum;
use super::math::{dot, matvec, rms_norm};
use super::{Config, Loader};

/// Where the rows of the n-gram table come from: a mapped artifact, a buffer, a file.
pub trait NgramTable {
    /// Writes the rows `rows` to `out`, one after another.
    fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<(), ArchError>;

    /// `rows` will be gathered soon. The model says so at the start of a step; the gather comes
    /// after the first block.
    fn prefetch(&self, _rows: &[u64]) {}
}

/// A table in memory.
#[derive(Debug, Clone)]
pub struct MemoryTable {
    pub dim: usize,
    pub values: Vec<f32>,
}

impl NgramTable for MemoryTable {
    fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<(), ArchError> {
        for (&r, out) in rows.iter().zip(out.chunks_exact_mut(self.dim)) {
            let row = self.values.get(r as usize * self.dim..(r as usize + 1) * self.dim);
            out.copy_from_slice(row.ok_or_else(|| ArchError::BadShape(format!("n-gram row {r} is not in the table")))?);
        }
        Ok(())
    }
}

/// The tokens before the current one that its n-grams reach, the last one first. Beyond the end of a
/// text there is nothing but ends of text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramContext(Vec<TokenId>);

/// Which rows of the table stand for the n-grams that end in a token.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramHash {
    dims: NgramDims,
}

impl NgramHash {
    pub fn new(dims: NgramDims) -> NgramHash {
        NgramHash { dims }
    }

    /// The context of the first token of a text.
    pub fn start(&self) -> NgramContext {
        NgramContext(vec![self.dims.eos; self.dims.max_n - 1])
    }

    pub fn push(&self, context: &mut NgramContext, token: TokenId) {
        if token == self.dims.eos {
            context.0.fill(token);
        } else {
            context.0.rotate_right(1);
            context.0[0] = token;
        }
    }

    /// One row per head: `heads_per_n` for the two-token n-gram, then as many for the next longer
    /// one, each the hash of the ids modulo the head's rows, in the head's part of the table.
    pub fn rows(&self, context: &NgramContext, token: TokenId) -> Vec<u64> {
        let d = &self.dims;
        let mut mixed = token as u64 * d.multipliers[0];
        let mut rows = Vec::with_capacity(d.head_rows.len());
        for (n, (sizes, offsets)) in d.head_rows.chunks(d.heads_per_n).zip(d.head_offsets.chunks(d.heads_per_n)).enumerate() {
            mixed ^= context.0[n] as u64 * d.multipliers[n + 1];
            rows.extend(sizes.iter().zip(offsets).map(|(size, offset)| mixed % size + offset));
        }
        rows
    }
}

pub struct NgramLayer {
    pub hash: NgramHash,
    branches: usize,
    dim: usize,
    eps: f32,
    /// The rows of a key per stream, then those of the value they share.
    input: Vec<f32>,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    conv: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NgramState {
    pub context: NgramContext,
    /// Normalised gated values, all streams, of the last `(conv − 1) · max_n` tokens, the oldest
    /// first.
    window: Vec<f32>,
}

impl NgramLayer {
    pub(super) fn load(c: &Config, n: &NgramDims, w: &mut Loader) -> Result<NgramLayer, ArchError> {
        let streams = c.branches * c.dim;
        Ok(NgramLayer {
            hash: NgramHash::new(n.clone()),
            branches: c.branches,
            dim: c.dim,
            eps: c.eps,
            input: w.get("input", &[streams + c.dim, n.embed_dim])?,
            key_norm: w.get("key_norm", &[streams])?,
            query_norm: w.get("query_norm", &[streams])?,
            conv_norm: w.get("conv_norm", &[streams])?,
            conv: w.get("conv", &[streams, n.conv])?,
        })
    }

    pub fn start(&self) -> NgramState {
        let d = &self.hash.dims;
        NgramState { context: self.hash.start(), window: vec![0.0; (d.conv - 1) * d.max_n * self.branches * self.dim] }
    }

    /// What is added to `streams`, given the token's rows of the table one after another (`embed`):
    ///
    /// ```text
    /// k_b, v = norm(W_k · e), W_v · e          a key per stream, one value
    /// a_b    = k_b · norm(h_b) / √d            how much stream b asks for it
    /// y_b    = σ(sign(a_b) · √|a_b|) · v
    /// out    = y + silu(conv(norm(y)))         depthwise, over the tokens 0, 3, 6 and 9 back
    /// ```
    pub fn step(&self, st: &mut NgramState, embed: &[f32], streams: &[f32]) -> Vec<f32> {
        let mut key = matvec(&self.input, embed);
        let value = key.split_off(streams.len());
        let key = rms_norm(&key, &self.key_norm, self.dim, self.eps);
        let query = rms_norm(streams, &self.query_norm, self.dim, self.eps);
        let mut out = Vec::with_capacity(streams.len());
        for (k, q) in key.chunks_exact(self.dim).zip(query.chunks_exact(self.dim)) {
            let a = dot(k, q) / (self.dim as f32).sqrt();
            // The root of nothing less than 10⁻⁶, and nothing at all of zero.
            let root = if a == 0.0 { 0.0 } else { a.abs().max(1e-6).sqrt().copysign(a) };
            let g = sigmoid(root);
            out.extend(value.iter().map(|v| g * v));
        }
        let width = out.len();
        st.window.extend(rms_norm(&out, &self.conv_norm, self.dim, self.eps));
        let taps = self.conv.len() / width;
        for (i, o) in out.iter_mut().enumerate() {
            *o += silu(tap_sum(&self.conv[i * taps..][..taps], &st.window[i..], width * self.hash.dims.max_n));
        }
        st.window.drain(..width);
        out
    }
}

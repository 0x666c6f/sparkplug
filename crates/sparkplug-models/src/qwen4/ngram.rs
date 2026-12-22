//! The n-gram layer (the reference calls it Per-Layer Embedding, PLE): hashed embeddings of the last
//! two and three tokens, added to the streams before one block.
//!
//! **The table is the model's largest tensor and its least read**: 160 million rows of 128 values,
//! 20.5 GB in the released FP8 form, of which a token reads 16. So the rows come from an
//! [`NgramTable`] that the caller provides, and never pass through the weights. Which rows a token
//! needs depends on token ids alone ([`NgramHash::rows`]): they are known when the token is, before
//! its embedding is looked up, and for a whole prompt at once.
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::TokenId;
use sparkplug_core::numerics::{sigmoid, silu};

use super::config::NgramDims;
use super::math::{dot, held, matvec, rms_norm, tap_sum};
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
pub struct NgramContext(pub Vec<TokenId>);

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
    rows: Elem,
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
    pub window: Vec<f32>,
}

impl NgramLayer {
    pub(super) fn load(c: &Config, n: &NgramDims, w: &mut Loader) -> Result<NgramLayer, ArchError> {
        let streams = c.branches * c.dim;
        Ok(NgramLayer {
            rows: w.rows,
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
        let e = self.rows;
        let mut key = held(e, matvec(e, &self.input, &held(e, embed.to_vec())));
        let value = key.split_off(streams.len());
        let key = rms_norm(e, &key, &self.key_norm, self.dim, self.eps);
        let query = rms_norm(e, streams, &self.query_norm, self.dim, self.eps);
        let mut out = Vec::with_capacity(streams.len());
        for (k, q) in key.chunks_exact(self.dim).zip(query.chunks_exact(self.dim)) {
            let g = sigmoid(signed_root(dot(e, k, q) / (self.dim as f32).sqrt()));
            out.extend(value.iter().map(|v| g * v));
        }
        let width = out.len();
        st.window.extend(held(e, rms_norm(e, &out, &self.conv_norm, self.dim, self.eps)));
        let taps = self.conv.len() / width;
        for (i, o) in out.iter_mut().enumerate() {
            *o += silu(tap_sum(e, &self.conv[i * taps..][..taps], &st.window[i..], width * self.hash.dims.max_n));
        }
        st.window.drain(..width);
        out
    }
}

/// `sign(a) · √|a|`. The root of nothing less than 10⁻⁶, and nothing at all of zero.
fn signed_root(a: f32) -> f32 {
    if a == 0.0 {
        0.0
    } else {
        a.abs().max(1e-6).sqrt().copysign(a)
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::close;
    use super::*;

    fn dims() -> NgramDims {
        NgramDims {
            block: 0,
            embed_dim: 2,
            heads_per_n: 1,
            max_n: 3,
            conv: 2,
            table_rows: 8,
            multipliers: vec![1, 3, 5],
            head_rows: vec![3, 5],
            head_offsets: vec![0, 3],
            eos: 2,
        }
    }

    #[test]
    fn hashes_by_hand() {
        let hash = NgramHash::new(dims());
        let mut c = hash.start();
        // Before a text there are two ends of text: 7·1 ^ 2·3 = 1, a remainder of 1 by 3; and
        // 1 ^ 2·5 = 11, a remainder of 1 by 5, in rows that begin at 3.
        assert_eq!(hash.rows(&c, 7), [1, 3 + 1]);
        hash.push(&mut c, 7);
        // 4 ^ 7·3 = 17 and 17 ^ 2·5 = 27.
        assert_eq!(hash.rows(&c, 4), [2, 3 + 2]);
        hash.push(&mut c, 4);
        // 6 ^ 4·3 = 10 and 10 ^ 7·5 = 41.
        assert_eq!(hash.rows(&c, 6), [1, 3 + 1]);
        hash.push(&mut c, 2);
        assert_eq!(c, hash.start());
    }

    #[test]
    fn a_root_keeps_its_sign_and_a_distance_from_zero() {
        close(&[4.0, -4.0, 1e-9, -1e-9, 0.0].map(signed_root), &[2.0, -2.0, 1e-3, -1e-3, 0.0]);
    }

    /// Two streams of four elements, one that a token's key fits and one that it is the opposite of.
    /// The convolution of the first element looks three tokens back in the first stream and at the
    /// token itself in the second.
    #[test]
    fn what_is_added_to_the_streams_by_hand() {
        let d = dims();
        let mut layer = NgramLayer {
            rows: Elem::F32,
            hash: NgramHash::new(d.clone()),
            branches: 2,
            dim: 4,
            eps: 0.0,
            // The keys are ones whatever the token's rows say. The value is [10, 0, 0, 0] for rows that
            // read [1, 0] and [0, 10, 0, 0] for rows that read [0, 1].
            input: [vec![1.0; 16], vec![10.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0]].concat(),
            key_norm: vec![1.0; 8],
            query_norm: vec![1.0; 8],
            conv_norm: vec![1.0; 8],
            conv: vec![0.0; 8 * d.conv],
        };
        (layer.conv[0], layer.conv[4 * 2 + 1]) = (100.0, 100.0);
        let streams = [3.0, 3.0, 3.0, 3.0, -5.0, -5.0, -5.0, -5.0];
        // Normalised, the queries are ones and minus ones: ±4 / √4, and the gates σ(±√2).
        let g = 1.0 / (1.0 + (-2f32.sqrt()).exp());
        let (hit, miss) = (10.0 * g, 10.0 * (1.0 - g));
        let mut st = layer.start();
        // The normalised value is [2, 0, 0, 0] whatever the gate made of it, and 100 · 2 is added to it.
        close(&layer.step(&mut st, &[1.0, 0.0], &streams), &[hit, 0.0, 0.0, 0.0, miss + 200.0, 0.0, 0.0, 0.0]);
        for _ in 1..3 {
            close(&layer.step(&mut st, &[0.0, 1.0], &streams), &[0.0, hit, 0.0, 0.0, 0.0, miss, 0.0, 0.0]);
        }
        // Three tokens after the first.
        close(&layer.step(&mut st, &[0.0, 1.0], &streams), &[200.0, hit, 0.0, 0.0, 0.0, miss, 0.0, 0.0]);
        close(&layer.step(&mut st, &[0.0, 1.0], &streams), &[0.0, hit, 0.0, 0.0, 0.0, miss, 0.0, 0.0]);
        // A stream at right angles to its key takes half.
        let y = layer.step(&mut st, &[0.0, 1.0], &[1.0, -1.0, 1.0, -1.0, 2.0, 2.0, -2.0, -2.0]);
        close(&y, &[0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0]);
    }
}

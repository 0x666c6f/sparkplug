//! The gated residual: four streams where other models have one.
//!
//! A sublayer reads a mix of the streams, element by element, and its output goes back into each of
//! them with a gain of its own. With `n = rms_norm(h)`, normalised stream by stream, and `B` streams:
//!
//! ```text
//! w     = σ(W_out · silu(W_in · n / B))       a weight per stream and element, through a low rank
//! x     = mean over streams of w ⊙ n          the sublayer's input: no other norm comes before it
//! g     = 2σ(W_g · n / B)                     a gain per stream
//! h_b  += g_b · sublayer(x)
//! ```
//!
//! After the last block one more mix, without gains, is what the head reads.
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::numerics::{sigmoid, silu};

use super::math::{held, matvec, rms_norm};
use super::{Config, Loader};

pub struct GatedResidual {
    rows: Elem,
    branches: usize,
    dim: usize,
    rank: usize,
    eps: f32,
    norm: Vec<f32>,
    /// `W_in`, then a row per stream of `W_g`: both read `n`, so one product gives both.
    mix_in: Vec<f32>,
    mix_out: Vec<f32>,
}

/// What a sublayer reads, and the gain with which each stream takes its output.
#[derive(Debug, Clone, PartialEq)]
pub struct Mixed {
    pub input: Vec<f32>,
    /// Empty after the last block.
    pub gains: Vec<f32>,
    rows: Elem,
}

impl GatedResidual {
    pub(super) fn load(c: &Config, w: &mut Loader, gains: bool) -> Result<GatedResidual, ArchError> {
        let streams = c.branches * c.dim;
        Ok(GatedResidual {
            rows: w.rows,
            branches: c.branches,
            dim: c.dim,
            rank: c.rank,
            eps: c.eps,
            norm: w.get("norm", &[streams])?,
            mix_in: w.get("mix_in", &[c.rank + if gains { c.branches } else { 0 }, streams])?,
            mix_out: w.get("mix_out", &[streams, c.rank])?,
        })
    }

    /// Mixes `streams` (`branches · dim` values, one stream after another).
    pub fn read(&self, streams: &[f32]) -> Mixed {
        let (e, b) = (self.rows, self.branches as f32);
        let n = held(e, rms_norm(e, streams, &self.norm, self.dim, self.eps));
        let mut low: Vec<f32> = matvec(e, &self.mix_in, &n).into_iter().map(|x| x / b).collect();
        let gains = held(e, low.split_off(self.rank).into_iter().map(|g| 2.0 * sigmoid(g)).collect());
        let low = held(e, low.into_iter().map(silu).collect());
        let mut input = vec![0f32; self.dim];
        for (i, (w, n)) in matvec(e, &self.mix_out, &low).into_iter().zip(&n).enumerate() {
            input[i % self.dim] += sigmoid(w) * n / b;
        }
        Mixed { input: held(e, input), gains, rows: e }
    }
}

impl Mixed {
    /// Adds the output of the sublayer that read this mix to every stream, times its gain.
    pub fn write(&self, streams: &mut [f32], out: &[f32]) {
        for (stream, g) in streams.chunks_exact_mut(out.len()).zip(&self.gains) {
            stream.copy_from_slice(&held(self.rows, stream.iter().zip(out).map(|(h, x)| h + g * x).collect()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::close;
    use super::*;

    /// Two streams of two elements through a mix of rank one, worked out by hand.
    #[test]
    fn two_streams_by_hand() {
        let r = GatedResidual {
            rows: Elem::F32,
            branches: 2,
            dim: 2,
            rank: 1,
            eps: 0.0,
            norm: vec![1.0, 2.0, 1.0, 1.0],
            // The low rank reads the first element and the last; the first stream's gain reads nothing,
            // the second's the third element.
            mix_in: [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]].concat(),
            mix_out: vec![0.0, 1.0, -1.0, 2.0],
        };
        // Root mean squares of 5: the mix reads 1.4, 0.2 · 2, 1 and −1, and its low rank silu(0.4 / 2).
        let mut h = [7.0, 1.0, 5.0, -5.0];
        let m = r.read(&h);
        close(&m.input, &[0.586_268, -0.171_888]);
        close(&m.gains, &[1.0, 1.462_117]);
        m.write(&mut h, &[10.0, -10.0]);
        close(&h, &[17.0, -9.0, 19.621_17, -19.621_17]);
    }
}

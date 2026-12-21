//! Gated DeltaNet: a recurrent mixer whose memory is a matrix per value head.
//!
//! For each token, with `u = W · x` giving q, k and v (convolved over the last four tokens, then
//! SiLU) and a gate `z`, and per value head a decay `g < 0` and a strength `β`:
//!
//! ```text
//! S  ← eᵍ · S                         forget
//! S  ← S + β · (v − S·k̂) ⊗ k̂         replace what the state holds for k̂ by v, a fraction β of it
//! o  = S · q̂ / √dk
//! y  = rms_norm(o) ⊙ σ(z)
//! ```
//!
//! This is the hybrid's GDP mixer with one key per head: K09's step for `householder = 1`, except
//! that a key head serves two value heads here, that the norm comes before the gate, and that the
//! gate is a sigmoid (docs/ADR-014-MUSE-QWEN4.md §5).
use sparkplug_core::error::ArchError;
use sparkplug_core::numerics::{sigmoid, silu, softplus};

use super::config::{DeltaNetDims, Gate};
use super::math::{dot, matvec, rms_norm, unit};
use super::{Config, Loader};

pub struct GatedDeltaNet {
    dims: DeltaNetDims,
    eps: f32,
    /// The rows of q, k, v, then of the gate.
    input: Vec<f32>,
    /// A row per value head for the decay, then one per value head for β.
    decay_beta: Vec<f32>,
    /// `conv` taps per channel of q, k and v, the oldest token's first.
    conv: Vec<f32>,
    /// `A_log`, then the bias of the decay.
    decay: Vec<f32>,
    norm: Vec<f32>,
    output: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaState {
    /// `[value_heads, value_dim, key_dim]`.
    s: Vec<f32>,
    /// q, k and v of the last `conv − 1` tokens before the convolution, the oldest first.
    window: Vec<f32>,
}

impl GatedDeltaNet {
    pub(super) fn load(c: &Config, w: &mut Loader) -> Result<GatedDeltaNet, ArchError> {
        let d = &c.delta_net;
        let (k, v) = (d.key_heads * d.key_dim, d.value_heads * d.value_dim);
        Ok(GatedDeltaNet {
            dims: d.clone(),
            eps: c.eps,
            input: w.get("input", &[2 * k + 2 * v, c.dim])?,
            decay_beta: w.get("decay_beta", &[2 * d.value_heads, c.dim])?,
            conv: w.get("conv", &[2 * k + v, d.conv])?,
            decay: w.get("decay", &[2 * d.value_heads])?,
            norm: w.get("norm", &[d.value_dim])?,
            output: w.get("output", &[c.dim, v])?,
        })
    }

    pub fn start(&self) -> DeltaState {
        let d = &self.dims;
        let channels = self.conv.len() / d.conv;
        DeltaState { s: vec![0.0; d.value_heads * d.value_dim * d.key_dim], window: vec![0.0; channels * (d.conv - 1)] }
    }

    /// The mixer's output for the next token.
    pub fn step(&self, st: &mut DeltaState, x: &[f32]) -> Vec<f32> {
        let d = &self.dims;
        let (heads, dk, dv) = (d.value_heads, d.key_dim, d.value_dim);
        let channels = self.conv.len() / d.conv;
        let mut u = matvec(&self.input, x);
        let gate = u.split_off(channels);
        st.window.extend(u);
        let c: Vec<f32> = self.conv.chunks_exact(d.conv).enumerate().map(|(i, taps)| silu(tap_sum(taps, &st.window[i..], channels))).collect();
        st.window.drain(..channels);
        let (q, rest) = c.split_at(d.key_heads * dk);
        let (k, v) = rest.split_at(d.key_heads * dk);

        let rows = matvec(&self.decay_beta, x);
        let mut out = Vec::with_capacity(heads * dv);
        for h in 0..heads {
            let key_head = h * d.key_heads / heads * dk;
            let (q, k) = (unit(&q[key_head..][..dk]), unit(&k[key_head..][..dk]));
            let decay = (-self.decay[h].exp() * softplus(rows[h] + self.decay[heads + h])).exp();
            let beta = sigmoid(rows[heads + h]);
            for (s, v) in st.s[h * dv * dk..][..dv * dk].chunks_exact_mut(dk).zip(&v[h * dv..]) {
                s.iter_mut().for_each(|s| *s *= decay);
                let delta = (v - dot(s, &k)) * beta;
                s.iter_mut().zip(&k).for_each(|(s, k)| *s += delta * k);
                out.push(dot(s, &q) / (dk as f32).sqrt());
            }
        }
        let gated = |g: f32| match d.gate {
            Gate::Sigmoid => sigmoid(g),
            Gate::Silu => silu(g),
        };
        let y: Vec<f32> = rms_norm(&out, &self.norm, dv, self.eps).into_iter().zip(gate).map(|(o, g)| o * gated(g)).collect();
        matvec(&self.output, &y)
    }
}

/// `Σ taps[j] · rows[j · stride]`: one channel of a depthwise convolution over rows of `stride`.
pub(super) fn tap_sum(taps: &[f32], rows: &[f32], stride: usize) -> f32 {
    taps.iter().zip(rows.iter().step_by(stride)).map(|(t, x)| *t as f64 * *x as f64).sum::<f64>() as f32
}

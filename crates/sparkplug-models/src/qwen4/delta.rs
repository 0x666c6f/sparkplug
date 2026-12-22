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
//! gate is a sigmoid (docs/ADRs/ADR-014-muse-qwen4.md §5).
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

#[cfg(test)]
mod tests {
    use super::super::math::close;
    use super::*;

    /// A mixer for inputs of `dim` whose matrices are zero, so that a token forgets half of what a
    /// state holds, writes half of what it has to say (β) and lets half of the output through; the
    /// convolution sees the current token alone, and the norm's weights are one.
    fn still(key_heads: usize, value_heads: usize, key_dim: usize, value_dim: usize, conv: usize, dim: usize) -> GatedDeltaNet {
        let (k, v) = (key_heads * key_dim, value_heads * value_dim);
        GatedDeltaNet {
            dims: DeltaNetDims { key_heads, value_heads, key_dim, value_dim, conv, gate: Gate::Sigmoid },
            eps: 0.0,
            input: vec![0.0; (2 * k + 2 * v) * dim],
            decay_beta: vec![0.0; 2 * value_heads * dim],
            conv: (0..(2 * k + v) * conv).map(|i| if i % conv == conv - 1 { 1.0 } else { 0.0 }).collect(),
            decay: vec![0.0; 2 * value_heads],
            norm: vec![1.0; value_dim],
            output: vec![0.0; dim * v],
        }
    }

    /// Two tokens with one key through two value heads, worked out by hand. The inputs are the unit
    /// vectors, so a matrix has the first token's numbers in its first column and the second's in its
    /// second; they are large where SiLU is to leave them alone.
    #[test]
    fn two_tokens_by_hand() {
        let mut m = still(1, 2, 4, 2, 2, 2);
        let column =
            |m: &mut GatedDeltaNet, token: usize, first: usize, x: &[f32]| x.iter().enumerate().for_each(|(i, x)| m.input[(first + i) * 2 + token] = *x);
        for token in 0..2 {
            column(&mut m, token, 0, &[100.0]);
            column(&mut m, token, 4, &[100.0]);
        }
        column(&mut m, 0, 8, &[32.0, 0.0, 0.0, 64.0]);
        column(&mut m, 1, 8, &[0.0, 48.0, 96.0, 0.0]);
        // The second token's gates: 3/4, 1/4, open, 1/2.
        let ln3 = 3f32.ln();
        column(&mut m, 1, 12, &[ln3, -ln3, 100.0, 0.0]);
        // The second head forgets three quarters, and its second token replaces all it holds of the key.
        m.decay[1] = 2f32.ln();
        m.decay_beta[3 * 2 + 1] = 100.0;
        m.norm = vec![1.0, 2.0];
        m.output = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]].concat();

        let held = |st: &DeltaState| -> Vec<f32> { st.s.iter().step_by(4).copied().collect() };
        let mut st = m.start();
        let y = m.step(&mut st, &[1.0, 0.0]);
        // Half of v, for the first element of the key.
        close(&held(&st), &[16.0, 0.0, 0.0, 32.0]);
        // The query is the key: o = [8, 0] and [0, 16], normalised [√2, 0] and [0, 2√2], and half of it.
        let r = 2f32.sqrt();
        close(&y, &[r / 2.0 + r, 0.0]);
        let y = m.step(&mut st, &[0.0, 1.0]);
        // [16, 0] / 2 = [8, 0], and halfway from there to [0, 48]; and [96, 0] whatever was there.
        close(&held(&st), &[4.0, 24.0, 96.0, 0.0]);
        // o = [2, 12] has a root mean square of √74.
        let n = 74f32.sqrt();
        close(&y, &[2.0 / n * 0.75, 2.0 * 12.0 / n * 0.25 + r]);
        // The norm hides the root of the key's width but for its ε: here as large as the mean square of
        // the first token's [8, 0].
        m.eps = 32.0;
        close(&m.step(&mut m.start(), &[1.0, 0.0]), &[0.5 + 16.0 / 160f32.sqrt(), 0.0]);
        // Nothing was written under another key.
        assert!(st.s.iter().enumerate().all(|(i, s)| i % 4 == 0 || *s == 0.0));
    }

    /// The oldest tap comes first, and what a token leaves for the next ones is what it was before the
    /// convolution.
    #[test]
    fn the_convolution_reaches_back_over_the_tokens_before() {
        let mut m = still(1, 1, 1, 1, 3, 2);
        // q and k are constant, v is the token's second element.
        (m.input[0], m.input[2], m.input[5]) = (100.0, 100.0, 1.0);
        m.conv[6..].copy_from_slice(&[1.0, 10.0, 100.0]);
        // β is 1: the state is the last v.
        m.decay_beta[2] = 100.0;
        let mut st = m.start();
        let v: Vec<f32> = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x| {
                m.step(&mut st, &[1.0, *x]);
                st.s.clone()
            })
            .collect();
        close(&v, &[100.0, 210.0, 321.0, 432.0]);
    }

    /// Two value heads each write under the key of theirs, and read with its query.
    #[test]
    fn neighbouring_value_heads_share_a_key_head() {
        let mut m = still(2, 4, 2, 1, 1, 1);
        // The first key head asks for and writes to the first element, the second for the second.
        for row in [0, 3, 4, 7] {
            m.input[row] = 100.0;
        }
        m.input[8..12].copy_from_slice(&[20.0, 40.0, 60.0, 80.0]);
        let mut st = m.start();
        m.step(&mut st, &[1.0]);
        close(&st.s, &[10.0, 0.0, 20.0, 0.0, 0.0, 30.0, 0.0, 40.0]);
    }
}

//! The FFN: routed experts at the model's full width, and a shared expert behind a gate.
use sparkplug_core::error::ArchError;
use sparkplug_core::numerics::{sigmoid, silu};

use super::math::{dot, matvec, softmax};
use super::{Config, Loader};

/// A SwiGLU MLP.
pub struct Expert {
    /// The rows of the gate, then of the up projection.
    input: Vec<f32>,
    output: Vec<f32>,
}

impl Expert {
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut gate = matvec(&self.input, x);
        let up = gate.split_off(gate.len() / 2);
        matvec(&self.output, &gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect::<Vec<_>>())
    }
}

pub struct Moe {
    top_k: usize,
    router: Vec<f32>,
    pub experts: Vec<Expert>,
    pub shared: Expert,
    shared_gate: Vec<f32>,
}

impl Moe {
    pub(super) fn load(c: &Config, w: &mut Loader) -> Result<Moe, ArchError> {
        let (m, d) = (&c.moe, c.dim);
        let mut expert = |input: &str, output: &str, hidden: usize| -> Result<Expert, ArchError> {
            Ok(Expert { input: w.get(input, &[2 * hidden, d])?, output: w.get(output, &[d, hidden])? })
        };
        let experts = (0..m.experts).map(|e| expert(&format!("experts.{e}.in"), &format!("experts.{e}.out"), m.hidden)).collect::<Result<_, _>>()?;
        let shared = expert("shared_in", "shared_out", m.shared_hidden)?;
        Ok(Moe { top_k: m.top_k, router: w.get("router", &[m.experts, d])?, experts, shared, shared_gate: w.get("shared_gate", &[d])? })
    }

    /// The routes of a token, heaviest first; the lower id of two equal ones. The reference takes a
    /// softmax over every expert and divides the best ones by their sum, which is the softmax over
    /// the best ones alone.
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let logits = matvec(&self.router, x);
        let mut best: Vec<usize> = (0..logits.len()).collect();
        best.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        best.truncate(self.top_k);
        let weights = softmax(&best.iter().map(|&e| logits[e]).collect::<Vec<_>>());
        best.into_iter().zip(weights).collect()
    }

    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let share = sigmoid(dot(&self.shared_gate, x));
        let mut out: Vec<f32> = self.shared.run(x).into_iter().map(|y| share * y).collect();
        for (e, weight) in self.route(x) {
            out.iter_mut().zip(self.experts[e].run(x)).for_each(|(o, y)| *o += weight * y);
        }
        out
    }
}

//! The FFN: routed experts at the model's full width, and a shared expert behind a gate.
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::numerics::{sigmoid, silu};

use super::math::{dot, held, matvec, softmax};
use super::{Config, Loader};

/// A SwiGLU MLP.
pub struct Expert {
    rows: Elem,
    /// The rows of the gate, then of the up projection.
    input: Vec<f32>,
    output: Vec<f32>,
}

impl Expert {
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        self.output(&self.hidden(x))
    }

    fn hidden(&self, x: &[f32]) -> Vec<f32> {
        let mut gate = matvec(self.rows, &self.input, x);
        let up = gate.split_off(gate.len() / 2);
        gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
    }

    fn output(&self, hidden: &[f32]) -> Vec<f32> {
        matvec(self.rows, &self.output, hidden)
    }
}

pub struct Moe {
    rows: Elem,
    top_k: usize,
    router: Vec<f32>,
    pub experts: Vec<Expert>,
    pub shared: Expert,
    shared_gate: Vec<f32>,
}

impl Moe {
    pub(super) fn load(c: &Config, w: &mut Loader) -> Result<Moe, ArchError> {
        let (m, d, rows) = (&c.moe, c.dim, w.rows);
        let mut expert = |input: &str, output: &str, hidden: usize| -> Result<Expert, ArchError> {
            Ok(Expert { rows, input: w.get(input, &[2 * hidden, d])?, output: w.get(output, &[d, hidden])? })
        };
        let experts = (0..m.experts).map(|e| expert(&format!("experts.{e}.in"), &format!("experts.{e}.out"), m.hidden)).collect::<Result<_, _>>()?;
        let shared = expert("shared_in", "shared_out", m.shared_hidden)?;
        Ok(Moe { rows, top_k: m.top_k, router: w.get("router", &[m.experts, d])?, experts, shared, shared_gate: w.get("shared_gate", &[d])? })
    }

    /// The routes of a token, heaviest first; the lower id of two equal ones. The reference takes a
    /// softmax over every expert and divides the best ones by their sum, which is the softmax over
    /// the best ones alone.
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let logits = matvec(self.rows, &self.router, x);
        let mut best: Vec<usize> = (0..logits.len()).collect();
        best.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        best.truncate(self.top_k);
        let weights = softmax(self.rows, &best.iter().map(|&e| logits[e]).collect::<Vec<_>>());
        best.into_iter().zip(weights).collect()
    }

    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let e = self.rows;
        let share = sigmoid(dot(e, &self.shared_gate, x));
        // The routed experts are one kernel's. The shared one is two launches of another's, with a row
        // between them and one after.
        let shared = held(e, self.shared.output(&held(e, self.shared.hidden(x))));
        let mut out: Vec<f32> = shared.into_iter().map(|y| share * y).collect();
        for (id, weight) in self.route(x) {
            out.iter_mut().zip(self.experts[id].run(x)).for_each(|(o, y)| *o += weight * y);
        }
        held(e, out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::close;
    use super::*;

    /// Experts of one hidden element, two of three routed to, worked out by hand.
    #[test]
    fn two_routes_and_the_shared_expert_by_hand() {
        // The gate reads the first element (SiLU leaves 100 alone), the up projection the second.
        let expert = |out: [f32; 2]| Expert { rows: Elem::F32, input: vec![100.0, 0.0, 0.0, 1.0], output: out.to_vec() };
        let m = Moe {
            rows: Elem::F32,
            top_k: 2,
            // Scores of 1, 3 and 1.
            router: [[1.0, 0.0], [3.0, 0.0], [1.0, 0.0]].concat(),
            experts: vec![expert([0.0, 0.01]), expert([0.01, 0.0]), expert([9.0, 9.0])],
            shared: expert([0.02, 0.02]),
            // Three quarters of it.
            shared_gate: vec![3f32.ln(), 0.0],
        };
        let x = [1.0, 2.0];
        close(&m.experts[1].run(&x), &[2.0, 0.0]);
        // The heaviest first; of two equal scores the lower id has the last place. The weights are the
        // softmax over the two, not over the three.
        let p = 2f32.exp() / (2f32.exp() + 1.0);
        let routes = m.route(&x);
        assert_eq!(routes.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 0]);
        close(&routes.iter().map(|r| r.1).collect::<Vec<_>>(), &[p, 1.0 - p]);
        close(&m.run(&x), &[3.0 + 2.0 * p, 3.0 + 2.0 * (1.0 - p)]);
    }
}

//! The arithmetic of the reference: values in f32, sums accumulated in f64 and rounded once.

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}

/// `w · x` for a row-major `w`.
pub(super) fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

/// `x / √(mean(x²) + ε) · w`, the mean taken over each run of `group` elements. A `w` shorter than
/// `x` is one that heads share, and is repeated.
pub(super) fn rms_norm(x: &[f32], w: &[f32], group: usize, eps: f32) -> Vec<f32> {
    debug_assert!(x.len() % w.len() == 0 && w.len() % group == 0);
    let mut out = Vec::with_capacity(x.len());
    for (run, w) in x.chunks_exact(group).zip(w.chunks_exact(group).cycle()) {
        let r = 1.0 / (dot(run, run) / group as f32 + eps).sqrt();
        out.extend(run.iter().zip(w).map(|(x, w)| x * r * w));
    }
    out
}

/// `x / √(Σx² + 10⁻⁶)`.
pub(super) fn unit(x: &[f32]) -> Vec<f32> {
    let r = 1.0 / (dot(x, x) + 1e-6).sqrt();
    x.iter().map(|x| x * r).collect()
}

pub(super) fn softmax(scores: &[f32]) -> Vec<f32> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let sum = e.iter().map(|&x| x as f64).sum::<f64>() as f32;
    e.into_iter().map(|x| x / sum).collect()
}

/// RoPE on the first elements of a head, in the rotate-half order: elements `i` and `i + n` turn
/// together, `n` being the number of frequencies. The rest of the head has no position.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Rotation(Vec<f32>);

impl Rotation {
    pub fn new(theta: f64, rotary_dim: usize) -> Rotation {
        Rotation((0..rotary_dim / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / rotary_dim as f64)) as f32).collect())
    }

    pub fn apply(&self, head: &mut [f32], position: usize) {
        let n = self.0.len();
        for (i, f) in self.0.iter().enumerate() {
            let (sin, cos) = (position as f32 * f).sin_cos();
            let (a, b) = (head[i], head[i + n]);
            (head[i], head[i + n]) = (a * cos - b * sin, b * cos + a * sin);
        }
    }
}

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
/// together, `n` being the number of frequencies. The rest of the head has no position. The
/// arithmetic is K15's.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Rotation(Vec<f32>);

impl Rotation {
    pub fn new(theta: f64, rotary_dim: usize) -> Rotation {
        Rotation((0..rotary_dim / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / rotary_dim as f64)) as f32).collect())
    }

    pub fn frequencies(&self) -> &[f32] {
        &self.0
    }

    pub fn apply(&self, head: &mut [f32], position: usize) {
        let n = self.0.len();
        for (i, f) in self.0.iter().enumerate() {
            let (sin, cos) = ((position as f32 * f) as f64).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            let (a, b) = (head[i], head[i + n]);
            (head[i], head[i + n]) = (a * cos - b * sin, b * cos + a * sin);
        }
    }
}

/// For numbers worked out by hand.
#[cfg(test)]
pub(super) fn close(got: &[f32], want: &[f32]) {
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 2e-6 * b.abs().max(1.0)), "{got:?}, expected {want:?}");
}

#[cfg(test)]
mod tests {
    use sparkplug_core::layouts::partial_rotation_order;

    use super::*;

    /// K15 turns element `i` with `i + hd / 2` by a table of `hd / 2` frequencies. Rotating a part of
    /// a head is that, bit for bit, on a head whose elements were put in another order and with zeros
    /// for the frequencies of those that do not turn (docs/ADRs/ADR-014-muse-qwen4.md §5). An artifact has
    /// its q and k heads in that order.
    #[test]
    fn a_partial_rotation_is_a_whole_one_in_another_order() {
        let (hd, turned) = (128, 64);
        let part = Rotation::new(1e7, turned);
        let order = partial_rotation_order(hd, turned);
        let whole = Rotation(part.0.iter().copied().chain(std::iter::repeat(0.0)).take(hd / 2).collect());
        let mut x: Vec<f32> = (0..hd).map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0).collect();
        for position in [0, 1, 77, 1_048_575] {
            let mut y: Vec<f32> = order.iter().map(|&i| x[i]).collect();
            part.apply(&mut x, position);
            whole.apply(&mut y, position);
            assert_eq!(y, order.iter().map(|&i| x[i]).collect::<Vec<_>>());
        }
    }
}

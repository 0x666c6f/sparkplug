//! The arithmetic of the reference: values in f32, and sums as the format of the rows ([`Elem`]) has
//! them. With FP32 rows they are accumulated in f64 and rounded once: that is the model. With BF16 rows
//! they are a device's, in f32 and in the order of the elements, and a row that one kernel leaves for
//! another, or in a slot, is rounded ([`held`]).
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::numerics::round_bf16;

pub(super) fn dot(e: Elem, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    sum_products(e, a.iter().zip(b))
}

fn sum_products<'a>(e: Elem, terms: impl Iterator<Item = (&'a f32, &'a f32)>) -> f32 {
    match e {
        Elem::F32 => terms.map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32,
        Elem::Bf16 => terms.map(|(x, y)| x * y).sum(),
    }
}

/// `w · x` for a row-major `w`.
pub(super) fn matvec(e: Elem, w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| dot(e, row, x)).collect()
}

/// `Σ taps[j] · rows[j · stride]`: one channel of a depthwise convolution over rows of `stride`.
pub(super) fn tap_sum(e: Elem, taps: &[f32], rows: &[f32], stride: usize) -> f32 {
    sum_products(e, taps.iter().zip(rows.iter().step_by(stride)))
}

/// A row as its format holds it.
pub(super) fn held(e: Elem, mut row: Vec<f32>) -> Vec<f32> {
    if e == Elem::Bf16 {
        row.iter_mut().for_each(|x| *x = round_bf16(*x));
    }
    row
}

/// `x / √(mean(x²) + ε) · w`, the mean taken over each run of `group` elements. A `w` shorter than
/// `x` is one that heads share, and is repeated.
pub(super) fn rms_norm(e: Elem, x: &[f32], w: &[f32], group: usize, eps: f32) -> Vec<f32> {
    debug_assert!(x.len() % w.len() == 0 && w.len() % group == 0);
    let mut out = Vec::with_capacity(x.len());
    for (run, w) in x.chunks_exact(group).zip(w.chunks_exact(group).cycle()) {
        let r = 1.0 / (dot(e, run, run) / group as f32 + eps).sqrt();
        out.extend(run.iter().zip(w).map(|(x, w)| x * r * w));
    }
    out
}

/// `x / √(Σx² + 10⁻⁶)`.
pub(super) fn unit(e: Elem, x: &[f32]) -> Vec<f32> {
    let r = 1.0 / (dot(e, x, x) + 1e-6).sqrt();
    x.iter().map(|x| x * r).collect()
}

pub(super) fn softmax(e: Elem, scores: &[f32]) -> Vec<f32> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let sum = match e {
        Elem::F32 => p.iter().map(|&x| x as f64).sum::<f64>() as f32,
        Elem::Bf16 => p.iter().sum(),
    };
    p.into_iter().map(|x| x / sum).collect()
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

    /// The same rotation of whole heads of `dim` elements, in the order that puts next to each other
    /// what K15 turns together (`partial_rotation_order`): an artifact's, and a slot's.
    pub fn of_heads(self, dim: usize) -> Rotation {
        Rotation(self.0.into_iter().chain(std::iter::repeat(0.0)).take(dim / 2).collect())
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
        let whole = part.clone().of_heads(hd);
        let mut x: Vec<f32> = (0..hd).map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0).collect();
        for position in [0, 1, 77, 1_048_575] {
            let mut y: Vec<f32> = order.iter().map(|&i| x[i]).collect();
            part.apply(&mut x, position);
            whole.apply(&mut y, position);
            assert_eq!(y, order.iter().map(|&i| x[i]).collect::<Vec<_>>());
        }
    }
}

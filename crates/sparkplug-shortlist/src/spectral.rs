//! An upper bound of the largest singular value of a matrix, proven in floating point
//! (docs/V2_SHORTLIST_QUANT.md §2.2).
//!
//! The errors a screen makes on all vocabulary rows at once are `E h`, where `E` is what it leaves
//! out of the rows, and `‖E h‖ ≤ σ(E) · ‖h‖` with `σ(E)` the largest singular value. A certificate
//! can rest on that only if the number it is given is not below `σ(E)`. Power iteration and its
//! relatives approach `σ(E)` from below, so they are no use here. [`operator_norm_up`] proves its
//! result instead:
//!
//! 1. `σ(E)²` is the largest eigenvalue of the Gram matrix `G` of the columns of `E`, or of its
//!    rows where there are fewer of them.
//! 2. No eigenvalue of `G` is above `μ` if `μ·I − G` has a Cholesky factorization. One that runs to
//!    its end in floating point is the exact factorization of a matrix that differs from `μ·I − G`
//!    by at most `(n + 1) · 2⁻⁵³` of its trace in norm (Higham, *Accuracy and Stability of
//!    Numerical Algorithms*, theorem 10.3), and the trace is at most `n·μ`. So it proves
//!    `μ · (1 + n · (n + 1) · 2⁻⁵³)`, whatever `G` is.
//! 3. A bisection looks for a small `μ`. It decides how tight the bound is, never whether it holds.
//!
//! All of this is relative, and holds as long as nothing under- or overflows. Where the squares of the
//! values come near the ends of the range of a double, the matrix is taken at another scale: times a
//! power of two, which changes no digit and is undone in the end ([`crate::fp`]).
//!
//! The cost is `rows · cols · min(rows, cols) / 2` multiply-adds and ten factorizations, once, when
//! a screen is built.
use rayon::prelude::*;

use crate::fp::{dot, larger, unit_scale, unscale_up, MAX_LEN, SLACK};

/// Rows of the matrix that are in memory at a time when the Gram matrix is that of the columns.
const PANEL: usize = 512;
/// Rows of a Gram matrix or of a factor that are worked on together, so that they stay in the cache.
const TILE: usize = 48;
/// The bisection ends when the bound is proven within this factor of one that could not be: 1 % of the singular value.
const CLOSE: f64 = 1.02;
/// The traces of a Gram matrix the bound is taken from as it is. Their products with each other are
/// normal numbers, and what a product of values loses to underflow is nothing beside them. The errors of
/// singles are far inside: between 10⁻⁹⁰ and 10⁹⁰.
const TRACES: std::ops::RangeInclusive<f64> = 1e-150..=1e150;

/// An upper bound of the largest singular value of the matrix `[rows, cols]` whose row `i` `fill`
/// writes: `‖E x‖ ≤ bound · ‖x‖` for every `x`. The values are taken as exact, whatever their size.
///
/// 0 for a matrix of zeros or without elements, and for no other. [`f64::INFINITY`] for one with a value
/// that is not finite, or whose bound is beyond a double.
pub fn operator_norm_up(rows: usize, cols: usize, fill: impl Fn(usize, &mut [f64]) + Sync) -> f64 {
    assert!(rows <= MAX_LEN && cols <= MAX_LEN, "a matrix of [{rows}, {cols}]: both sides must be at most {MAX_LEN}");
    if let Some(bound) = bound_as_it_is(rows, cols, &fill) {
        return bound;
    }
    let of_row = |row: &mut Vec<f64>, i: usize| {
        fill(i, row);
        row.iter().map(|v| v.abs()).fold(0.0, larger)
    };
    let most = (0..rows).into_par_iter().map_init(|| vec![0f64; cols], of_row).reduce(|| 0.0, larger);
    if most == 0.0 {
        return 0.0;
    }
    if !most.is_finite() {
        return f64::INFINITY;
    }
    // With the largest value near 1 the trace is between 2⁻¹⁰⁴ and 2⁴⁴.
    let scale = unit_scale(most);
    let scaled = |i: usize, row: &mut [f64]| {
        fill(i, row);
        row.iter_mut().for_each(|v| *v *= scale);
    };
    bound_as_it_is(rows, cols, &scaled).map_or(f64::INFINITY, |bound| unscale_up(bound, scale))
}

/// The bound without another scale; `None` where the trace is not one of [`TRACES`].
fn bound_as_it_is(rows: usize, cols: usize, fill: &(impl Fn(usize, &mut [f64]) + Sync)) -> Option<f64> {
    let (order, gram) = gram(rows, cols, fill);
    let trace: f64 = (0..order).map(|j| gram[j * order + j]).sum();
    // Every element of the Gram matrix is a sum of at most 2²⁰ products, off by less than 2⁻³³ of the norms
    // it is made of: less than that share of the trace in norm. The slack covers it with a margin of eight.
    TRACES.contains(&trace).then(|| (largest_eigenvalue_up(&gram, order, trace) + SLACK * trace).sqrt() * (1.0 + SLACK))
}

/// The Gram matrix of the columns, or of the rows if there are fewer: its order and its lower triangle.
fn gram(rows: usize, cols: usize, fill: &(impl Fn(usize, &mut [f64]) + Sync)) -> (usize, Vec<f64>) {
    let written = |first: usize, len: usize| {
        let mut values = vec![0f64; len * cols];
        values.par_chunks_exact_mut(cols.max(1)).enumerate().for_each(|(i, row)| fill(first + i, row));
        values
    };
    if rows <= cols {
        let mut gram = vec![0f64; rows * rows];
        add_products(&mut gram, rows, &written(0, rows), cols);
        return (rows, gram);
    }
    let mut gram = vec![0f64; cols * cols];
    for first in (0..rows).step_by(PANEL) {
        let len = PANEL.min(rows - first);
        let panel = written(first, len);
        let mut columns = vec![0f64; len * cols];
        columns.par_chunks_exact_mut(len).enumerate().for_each(|(k, column)| column.iter_mut().enumerate().for_each(|(i, v)| *v = panel[i * cols + k]));
        add_products(&mut gram, cols, &columns, len);
    }
    (cols, gram)
}

/// Adds the products of `n` vectors of `len` with each other to the lower triangle of `gram`.
fn add_products(gram: &mut [f64], n: usize, vectors: &[f64], len: usize) {
    let vector = |j: usize| &vectors[j * len..(j + 1) * len];
    gram.par_chunks_mut(TILE * n.max(1)).enumerate().for_each(|(tile, rows)| {
        let first = tile * TILE;
        for others in (0..=first).step_by(TILE) {
            for (j, row) in (first..).zip(rows.chunks_exact_mut(n)) {
                for (k, sum) in (others..=j).zip(&mut row[others..]).take(TILE) {
                    *sum += dot(vector(j), vector(k));
                }
            }
        }
    });
}

/// An upper bound of the largest eigenvalue of a symmetric matrix without negative ones, given by
/// its lower triangle and its trace, one of [`TRACES`].
fn largest_eigenvalue_up(gram: &[f64], n: usize, trace: f64) -> f64 {
    // The eigenvalues add up to the trace: the largest is at most that, and at least their mean. Each step
    // takes the root of what the two are apart by, from 2²⁰ at most: ten of them. (A product that was 0 would
    // be a bound no step gets away from.)
    let (mut below, mut proven) = (trace / n as f64, trace);
    while proven > CLOSE * below {
        let bound = (below * proven).sqrt();
        if factorizes(gram, n, bound) {
            proven = bound;
        } else {
            below = bound;
        }
    }
    // Twice what the backward error of the factorization and the rounding of its diagonal and of the trace come to.
    proven * (1.0 + ((n + 2) as f64).powi(2) * f64::EPSILON)
}

/// Whether the Cholesky factorization of `bound · I − gram` runs to its end: no eigenvalue of `gram`
/// is above `bound` then, but for the backward error in the documentation of this module.
///
/// An element of the factor is `(a − Σ products) / pivot`, one of the diagonal the root of
/// `a − Σ squares`, as in the theorem, which holds for sums in any order. The rows below a tile
/// take their elements in its columns together.
fn factorizes(gram: &[f64], n: usize, bound: f64) -> bool {
    let mut factor: Vec<f64> = gram.par_iter().map(|&g| -g).collect();
    factor.iter_mut().step_by(n + 1).for_each(|a| *a += bound);
    for first in (0..n).step_by(TILE) {
        let end = (first + TILE).min(n);
        for j in first..end {
            let (above, row) = factor.split_at_mut(j * n);
            eliminate(&mut row[..n], above, n, first..j);
            let pivot = row[j] - dot(&row[..j], &row[..j]);
            // Also false for a pivot that is not a number.
            if !(pivot > 0.0 && pivot.is_finite()) {
                return false;
            }
            row[j] = pivot.sqrt();
        }
        let (done, below) = factor.split_at_mut(end * n);
        below.par_chunks_exact_mut(n).for_each(|row| eliminate(row, done, n, first..end));
    }
    true
}

/// The elements of `row` in `columns`, from the rows of the factor that end in them.
fn eliminate(row: &mut [f64], factor: &[f64], n: usize, columns: std::ops::Range<usize>) {
    for k in columns {
        let other = &factor[k * n..=k * n + k];
        row[k] = (row[k] - dot(&row[..k], &other[..k])) / other[k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_exl3::synth::gaussian;

    fn bound_of(values: &[f64], rows: usize, cols: usize) -> f64 {
        assert_eq!(values.len(), rows * cols);
        operator_norm_up(rows, cols, |i, out| out.copy_from_slice(&values[i * cols..(i + 1) * cols]))
    }

    fn norm(x: &[f64]) -> f64 {
        x.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// `‖E x‖ / ‖x‖` after many steps of power iteration: at most the largest singular value, and close to it.
    fn reached(values: &[f64], cols: usize) -> f64 {
        let mut x: Vec<f64> = gaussian(3, cols).iter().map(|&v| v as f64).collect();
        let mut best = 0f64;
        for _ in 0..400 {
            let y: Vec<f64> = values.chunks_exact(cols).map(|row| dot(row, &x)).collect();
            best = best.max(norm(&y) / norm(&x));
            let mut next = vec![0f64; cols];
            for (row, &y) in values.chunks_exact(cols).zip(&y) {
                next.iter_mut().zip(row).for_each(|(n, &e)| *n += y * e);
            }
            let scale = 1.0 / norm(&next);
            x = next.iter().map(|v| v * scale).collect();
        }
        best
    }

    #[test]
    fn the_bound_is_above_the_largest_singular_value_and_close_to_it() {
        // Wide, square, tall, tall with several panels, orders that end within a tile and on its edge.
        for (seed, (rows, cols)) in [(5, 40), (48, 48), (49, 97), (200, 31), (2 * PANEL + 7, 53), (1_100, 96)].into_iter().enumerate() {
            let values: Vec<f64> = gaussian(100 + seed as u64, rows * cols).iter().map(|&v| v as f64).collect();
            let (bound, reached) = (bound_of(&values, rows, cols), reached(&values, cols));
            assert!(bound >= reached, "[{rows}, {cols}]: {bound} is below {reached}, which a vector reaches");
            assert!(bound <= 1.012 * reached, "[{rows}, {cols}]: {bound} against {reached}");
            // The edge of Marchenko and Pastur for a random matrix.
            let edge = (rows as f64).sqrt() + (cols as f64).sqrt();
            assert!(bound < 1.1 * edge && bound > 0.75 * edge, "[{rows}, {cols}]: {bound}, a random matrix has about {edge}");
        }
    }

    #[test]
    fn matrices_of_known_norm() {
        let close = |bound: f64, want: f64, what: &str| assert!(bound >= want && bound <= 1.0101 * want, "{what}: {bound} for {want}");
        // A diagonal matrix: its largest element, wherever it is.
        for at in [0usize, 47, 48, 99] {
            let mut diagonal = vec![0f64; 100 * 100];
            (0..100).for_each(|j| diagonal[j * 101] = if j == at { -7.0 } else { 6.9 * (j as f64 / 100.0) });
            close(bound_of(&diagonal, 100, 100), 7.0, "diagonal");
        }
        // Rank one: the product of the norms, for a sum of squares as large as the trace.
        let (u, v): (Vec<f64>, Vec<f64>) = ((0..700).map(|i| (i % 5) as f64 - 2.0).collect(), (0..60).map(|k| 0.1 * k as f64).collect());
        let outer: Vec<f64> = u.iter().flat_map(|a| v.iter().map(move |b| a * b)).collect();
        close(bound_of(&outer, 700, 60), norm(&u) * norm(&v), "rank one, tall");
        close(operator_norm_up(60, 700, |k, out| out.iter_mut().zip(&u).for_each(|(o, a)| *o = a * v[k])), norm(&u) * norm(&v), "rank one, wide");
        // Equal singular values: the mean of the eigenvalues is the largest, and the trace is n times that.
        close(operator_norm_up(64, 64, |i, out| out[63 - i] = 3.0), 3.0, "a scaled permutation");
        // One row, one column, one value.
        close(bound_of(&[3.0, 4.0], 1, 2), 5.0, "a row");
        close(bound_of(&[3.0, 4.0], 2, 1), 5.0, "a column");
        close(bound_of(&[-2.5], 1, 1), 2.5, "a value");
    }

    #[test]
    fn scales_zeros_and_values_that_are_not_finite() {
        let values: Vec<f64> = gaussian(9, 120 * 40).iter().map(|&v| v as f64).collect();
        let plain = bound_of(&values, 120, 40);
        // Errors of rows at either end of the range of a single: no overflow, no underflow.
        for scale in [1e-38, 1e-20, 1e20, 1e38] {
            let scaled: Vec<f64> = values.iter().map(|v| v * scale).collect();
            let bound = bound_of(&scaled, 120, 40);
            assert!((bound / (plain * scale) - 1.0).abs() < 0.011, "at a scale of {scale}: {bound}");
            assert!(bound >= reached(&scaled, 40));
        }
        // Both in one matrix: the large rows decide.
        let mut mixed = values.clone();
        mixed[..60 * 40].iter_mut().for_each(|v| *v *= 1e30);
        mixed[60 * 40..].iter_mut().for_each(|v| *v *= 1e-30);
        let bound = bound_of(&mixed, 120, 40);
        assert!(bound >= reached(&mixed, 40) && bound <= 1.012 * reached(&mixed, 40));

        assert_eq!(bound_of(&[0.0; 600], 30, 20), 0.0);
        assert_eq!((operator_norm_up(0, 5, |_, _| {}), operator_norm_up(5, 0, |_, _| {})), (0.0, 0.0));
        for (rows, cols) in [(30, 20), (20, 30)] {
            let with = |value: f64, others: f64| {
                let mut one = vec![others; 600];
                one[333] = value;
                bound_of(&one, rows, cols)
            };
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!([0.0, 0.5, 1e-200, 1e200].iter().all(|&others| with(bad, others) == f64::INFINITY), "a value of {bad} in [{rows}, {cols}]");
            }
            // A value whose square is beyond a double is a value like any other, and alone it is the norm.
            for alone in [1e200, -1e160, f64::MAX / 2.0, -1e-200, 1e-320] {
                let bound = with(alone, 0.0);
                assert!(bound >= alone.abs() && bound <= 1.0101 * alone.abs() + f64::from_bits(1), "{alone:e} alone in [{rows}, {cols}]: {bound:e}");
            }
            assert!(with(1e200, 0.5) >= 1e200 && with(1e200, 0.5) <= 1.0101e200, "beside it the others are nothing");
            assert_eq!(with(f64::MAX, f64::MAX), f64::INFINITY, "a norm beyond a double");
        }
    }

    #[test]
    fn the_bound_is_as_close_at_either_end_of_the_range_of_a_double() {
        // A random matrix, one with equal singular values (the trace is n times the largest eigenvalue) and one of
        // rank one (the trace is the largest), times every power of two their values allow. Below 2⁻¹⁰²² digits are
        // lost, so the reference is taken from the values themselves, scaled back.
        let (rows, cols) = (20, 12);
        let random: Vec<f64> = gaussian(21, rows * cols).iter().map(|&v| v as f64).collect();
        let equal: Vec<f64> = (0..rows * cols).map(|at| if at / cols == at % cols { 1.0 } else { 0.0 }).collect();
        let flat = vec![1.0; rows * cols];
        for (what, values) in [("random", random), ("equal", equal), ("rank one", flat)] {
            for exponent in (-1060..=1015).step_by(25).chain([-538, -537, -512, -511, -250, -249, 249, 250, 511, 512]) {
                let halves = [exponent / 2, exponent - exponent / 2].map(|e| 2f64.powi(e));
                let there: Vec<f64> = values.iter().map(|v| v * halves[0] * halves[1]).collect();
                let back: Vec<f64> = there.iter().map(|v| v / halves[0] / halves[1]).collect();
                let bound = bound_of(&there, rows, cols) / halves[0] / halves[1];
                let reached = reached(&back, cols);
                assert!(bound >= reached * (1.0 - 1e-12), "{what} at 2^{exponent}: {bound} is below {reached}");
                assert!(bound <= 1.0125 * reached, "{what} at 2^{exponent}: {bound} for {reached}");
            }
        }
    }

    #[test]
    fn ill_conditioned_matrices_are_bounded_by_their_largest_singular_value() {
        // U · diag(s) · Vᵀ with reflections for U and V, so the singular values are known: they fall by up to 300
        // orders of magnitude, or all but one are nothing beside it, or two are the same.
        let n = 60;
        let reflection = |seed: u64| {
            let v: Vec<f64> = gaussian(seed, n).iter().map(|&v| v as f64).collect();
            let square = norm(&v).powi(2);
            move |i: usize, k: usize| (i == k) as u32 as f64 - 2.0 * v[i] * v[k] / square
        };
        let (u, v) = (reflection(31), reflection(32));
        let falling = |by: f64| -> Vec<f64> { (0..n).map(|j| 10f64.powf(-by * j as f64)).collect() };
        let mut twice = falling(0.3);
        twice[1] = 1.0;
        for (what, singular) in [("slowly", falling(0.05)), ("fast", falling(0.5)), ("to nothing", falling(5.0)), ("after the second", twice)] {
            let values: Vec<f64> = (0..n * n).map(|at| (0..n).map(|j| u(at / n, j) * singular[j] * v(at % n, j)).sum()).collect();
            let bound = bound_of(&values, n, n);
            assert!((1.0 - 1e-12..=1.0101).contains(&bound), "singular values that fall {what}: {bound} for 1");
            // Without half of its columns the matrix has less norm, and no more rank.
            let half: Vec<f64> = values.chunks_exact(n).flat_map(|row| &row[..n / 2]).copied().collect();
            assert!(bound_of(&half, n, n / 2) >= reached(&half, n / 2) && bound_of(&half, n, n / 2) <= bound * 1.0101);
        }
    }

    #[test]
    fn a_factorization_that_ends_proves_its_bound_and_one_below_it_does_not() {
        // Eigenvalues 1 and 3.
        let gram = [2.0, 0.0, 1.0, 2.0];
        assert!(factorizes(&gram, 2, 3.0 + 1e-12) && !factorizes(&gram, 2, 3.0 - 1e-12) && !factorizes(&gram, 2, 1.5));
        assert!(!factorizes(&gram, 2, f64::NAN) && !factorizes(&gram, 2, f64::INFINITY));
        let bound = largest_eigenvalue_up(&gram, 2, 4.0);
        assert!((3.0..=3.0 * CLOSE).contains(&bound), "{bound}");
        // A symmetric matrix that is not positive, eigenvalues 3 and −1: the difference from any bound above 3 is.
        let indefinite = [1.0, 0.0, 2.0, 1.0];
        assert!(factorizes(&indefinite, 2, 3.0 + 1e-12) && !factorizes(&indefinite, 2, 3.0 - 1e-12) && !factorizes(&indefinite, 2, 0.0));
        assert!(!factorizes(&[f64::NAN, 0.0, 0.0, 1.0], 2, 9.0) && !factorizes(&[1.0, 0.0, f64::NAN, 1.0], 2, 9.0));
        // Across the tiles, against the exact spectrum: `D + c·1·1ᵀ` with `D = d·I` has d + c·n once and d else.
        let n = 3 * TILE + 5;
        let gram: Vec<f64> = (0..n * n).map(|at| if at / n == at % n { 1.5 } else { 0.5 }).collect();
        let top = 1.0 + 0.5 * n as f64;
        assert!(factorizes(&gram, n, top * (1.0 + 1e-12)) && !factorizes(&gram, n, top * (1.0 - 1e-12)));
    }
}

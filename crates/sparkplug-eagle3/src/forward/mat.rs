//! A drafter's matrices and their products with vectors, which are nearly all that a draft costs on a CPU.
//!
//! The engine's reference kernels add up a row in the order of its columns, and a draft is theirs to the bit. In that
//! order every sum waits for the one before it, and a core that has nothing else to do waits most of the time. So
//! different sums share a vector register here: those of four rows with one vector, or those of two rows with
//! [`LANES`] vectors, for which the matrix comes out of memory once. Each is the sum that a loop over the row makes,
//! but for what a NaN carries.
//!
//! At NemoChonk-Nano's widths and on one Cortex-X925, a draft behind 5,633 rows takes 40 ms and not 119, and 32 rows of a
//! prompt take 74 ms and not 847 `[MEASURED-CPU: benches/hot_path.rs]`.
use sparkplug_core::layouts::GroupMatrix;

/// The columns that share a scale in INT4 and MXFP8.
const GROUP: usize = 32;

/// The vectors that share a pass over a matrix.
pub(crate) const LANES: usize = 16;

/// So few vectors are done sooner one after the other.
const FEW: usize = 3;

/// A decoded linear weight `[n, k]`.
#[derive(Debug, Clone, PartialEq)]
pub enum Mat {
    /// Row-major FP32 values (a RAW_BF16 tensor, or the HF tensor itself).
    Dense { n: usize, k: usize, w: Vec<f32> },
    /// INT4 or MXFP8: per-32-column groups, the scale applied to each group's partial sum (K03).
    Group(GroupMatrix),
}

impl Mat {
    pub fn dense(n: usize, k: usize, w: Vec<f32>) -> Mat {
        assert_eq!(w.len(), n * k, "dense matrix [{n}, {k}]");
        Mat::Dense { n, k, w }
    }
    pub fn zeros(n: usize, k: usize) -> Mat {
        Mat::dense(n, k, vec![0.0; n * k])
    }
    pub fn n(&self) -> usize {
        match self {
            Mat::Dense { n, .. } => *n,
            Mat::Group(g) => g.n,
        }
    }
    pub fn k(&self) -> usize {
        match self {
            Mat::Dense { k, .. } => *k,
            Mat::Group(g) => g.k,
        }
    }
    /// `W · x` in FP32, each row's dot in index order.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        self.matvecs(&[x]).remove(0)
    }
    /// [`Self::matvec`] of every one of `xs`.
    pub(super) fn matvecs(&self, xs: &[impl AsRef<[f32]>]) -> Vec<Vec<f32>> {
        let (n, k) = (self.n(), self.k());
        assert!(xs.iter().all(|x| x.as_ref().len() == k), "a vector for a matrix [{n}, {k}]");
        let (w, scale) = match self {
            Mat::Dense { w, .. } => (w, None),
            Mat::Group(g) => (&g.q, Some(&g.scale[..])),
        };
        products(&(0..n).map(|r| &w[r * k..(r + 1) * k]).collect::<Vec<_>>(), scale, xs)
    }
}

/// The dots of `rows`, wherever they are, with every one of `xs`: for each of these a value per row. With `scale`, the
/// partial sum of every 32 columns has one, row by row.
pub(super) fn products(rows: &[&[f32]], scale: Option<&[f32]>, xs: &[impl AsRef<[f32]>]) -> Vec<Vec<f32>> {
    let few = |xs: &[_]| xs.chunks(1).flat_map(|x| pass(rows, scale, x, four)).collect();
    xs.chunks(LANES).flat_map(|xs| if xs.len() <= FEW { few(xs) } else { pass(rows, scale, xs, two) }).collect()
}

/// The sums of `R` rows with `L` vectors.
type Sums<const R: usize, const L: usize> = [[f32; L]; R];

/// [`products`] with up to `L` vectors, `R` rows at a time. `add` goes on with the sums of these over some columns, of
/// which it is given the values of the rows and those of the vectors.
#[inline(always)]
fn pass<const R: usize, const L: usize>(
    rows: &[&[f32]],
    scale: Option<&[f32]>,
    xs: &[impl AsRef<[f32]>],
    add: impl Fn([&[f32]; R], &[[f32; L]], Sums<R, L>) -> Sums<R, L>,
) -> Vec<Vec<f32>> {
    let (n, k) = (rows.len(), xs[0].as_ref().len());
    // The first values of all vectors, then the second ones. A lane without a vector has zeros.
    let mut x = vec![[0.0; L]; k];
    for (lane, v) in xs.iter().enumerate() {
        x.iter_mut().zip(v.as_ref()).for_each(|(x, v)| x[lane] = *v);
    }
    let mut ys = vec![vec![0.0; n]; xs.len()];
    for first in (0..n).step_by(R) {
        // The last ones are filled up with the very last: a row takes as long as `R` of them.
        let at: [usize; R] = std::array::from_fn(|r| (first + r).min(n - 1));
        let values = at.map(|r| &rows[r][..k]);
        let sums = match scale {
            // Rust's sum of nothing is −0, and so is the reference's.
            None => add(values, &x, [[-0.0; L]; R]),
            Some(scale) => {
                let scales = at.map(|r| &scale[r * (k / GROUP)..(r + 1) * (k / GROUP)]);
                let mut total = [[0.0; L]; R];
                for (g, x) in x.chunks_exact(GROUP).enumerate() {
                    let sums = add(values.map(|w| &w[g * GROUP..(g + 1) * GROUP]), x, [[0.0; L]; R]);
                    for ((total, sums), scale) in total.iter_mut().zip(sums).zip(scales) {
                        total.iter_mut().zip(sums).for_each(|(t, s)| *t += scale[g] * s);
                    }
                }
                total
            }
        };
        for (r, sums) in at.into_iter().zip(sums) {
            ys.iter_mut().zip(sums).for_each(|(y, s)| y[r] = s);
        }
    }
    ys
}

/// Four rows with one vector, in blocks of four columns: those the compiler turns on their side, so that the four
/// values of a column are in one register.
#[inline(always)]
fn four(rows: [&[f32]; 4], x: &[[f32; 1]], mut sums: Sums<4, 1>) -> Sums<4, 1> {
    let whole = x.len() / 4 * 4;
    for at in (0..whole).step_by(4) {
        let ([a, b, c, d], x) = (rows.map(|r| &r[at..at + 4]), &x[at..at + 4]);
        for i in 0..4 {
            sums.iter_mut().zip([a[i], b[i], c[i], d[i]]).for_each(|([s], w)| *s += w * x[i][0]);
        }
    }
    for i in whole..x.len() {
        sums.iter_mut().zip(rows).for_each(|([s], r)| *s += r[i] * x[i][0]);
    }
    sums
}

/// Two rows with [`LANES`] vectors, a column after the other: as many sums as there are registers for.
#[inline(always)]
fn two([a, b]: [&[f32]; 2], x: &[[f32; LANES]], mut sums: Sums<2, LANES>) -> Sums<2, LANES> {
    for ((a, b), x) in a.iter().zip(b).zip(x) {
        for (sums, w) in sums.iter_mut().zip([a, b]) {
            sums.iter_mut().zip(x).for_each(|(s, x)| *s += w * x);
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use sparkplug_format::fixture::Rng;

    use super::*;

    /// All NaNs are alike.
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| if x.is_nan() { f32::NAN } else { *x }.to_bits()).collect()
    }

    /// The products as the reference kernels make them: `Matrix::matvec` of `reference/common.rs`.
    fn by_the_reference(m: &Mat, x: &[f32]) -> Vec<f32> {
        match m {
            Mat::Dense { n, k, w } => (0..*n).map(|r| w[r * k..(r + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum()).collect(),
            Mat::Group(g) => {
                let mut y = vec![0.0; g.n];
                g.matvec(x, &mut y);
                y
            }
        }
    }

    fn check(m: &Mat, xs: &[Vec<f32>], what: &str) {
        let want: Vec<Vec<u32>> = xs.iter().map(|x| bits(&by_the_reference(m, x))).collect();
        let one: Vec<Vec<u32>> = xs.iter().map(|x| bits(&m.matvec(x))).collect();
        assert!(one == want, "{what}, vector by vector");
        let all: Vec<Vec<u32>> = m.matvecs(xs).iter().map(|y| bits(y)).collect();
        assert!(all == want, "{what}, {} vectors at once", xs.len());
    }

    /// A matrix in either format.
    fn both(rng: &mut Rng, n: usize, k: usize, mut value: impl FnMut(&mut Rng) -> f32) -> [Mat; 2] {
        let mut values = |of: usize| (0..of).map(|_| value(rng)).collect::<Vec<f32>>();
        [Mat::dense(n, k, values(n * k)), Mat::Group(GroupMatrix { n, k, q: values(n * k), scale: values(n * (k / GROUP)) })]
    }

    #[test]
    fn every_shape_of_product_is_the_reference_s_to_the_bit() {
        let mut rng = Rng::new(1);
        // Of widths so different that a sum in any other order is another one.
        let mut value = |rng: &mut Rng| rng.normal() * 2f32.powi((rng.next_u64() % 24) as i32 - 12);
        for n in [1, 2, 3, 4, 5, 7, 8, 17] {
            for k in [1, 2, 3, 4, 5, 31, 32, 64, 70, 160] {
                let vectors = [1, FEW, FEW + 1, LANES, LANES + 1, 2 * LANES + FEW + 1][(n + k) % 6];
                let xs: Vec<Vec<f32>> = (0..vectors).map(|_| (0..k).map(|_| value(&mut rng)).collect()).collect();
                for m in both(&mut rng, n, k, &mut value) {
                    check(&m, &xs, &format!("[{n}, {k}]"));
                }
            }
        }
        // They are: of long rows, the sum from the other end is hardly ever the same.
        let [m, _] = both(&mut rng, 64, 160, &mut value);
        let x: Vec<f32> = (0..160).map(|_| value(&mut rng)).collect();
        let Mat::Dense { w, .. } = &m else { unreachable!() };
        let turned = Mat::dense(64, 160, w.chunks(160).flat_map(|r| r.iter().rev().copied()).collect());
        let other = turned.matvec(&x.iter().rev().copied().collect::<Vec<_>>());
        assert!(other.iter().zip(m.matvec(&x)).filter(|(a, b)| **a != *b).count() > 32);
    }

    #[test]
    fn a_zero_keeps_its_sign_and_what_is_no_number_stays_in_its_row_and_its_lane() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45, -1e-45, -0.0, 0.0];
        let mut rng = Rng::new(2);
        for one_in in [1, 4, 40, 400] {
            let mut value = |rng: &mut Rng| if rng.next_u64() % one_in == 0 { odd[(rng.next_u64() % 10) as usize] } else { rng.normal() };
            for (n, k) in [(6, 33), (9, 64)] {
                let xs: Vec<Vec<f32>> = (0..LANES + 2).map(|_| (0..k).map(|_| value(&mut rng)).collect()).collect();
                for m in both(&mut rng, n, k, &mut value) {
                    check(&m, &xs, &format!("one value in {one_in} of [{n}, {k}] is odd"));
                }
            }
        }
        // Zeros only, of either sign.
        for (w, x) in [(0.0, 0.0), (-0.0, 1.0), (0.0, -1.0), (-0.0, -0.0)] {
            for m in both(&mut rng, 5, 64, |_| w) {
                check(&m, &vec![vec![x; 64]; 5], &format!("{w} by {x}"));
            }
        }
    }

    #[test]
    fn a_product_with_nothing_is_nothing() {
        for m in both(&mut Rng::new(3), 0, 64, |_| 1.0) {
            check(&m, &vec![vec![1.0; 64]; 5], "no rows");
        }
        for m in both(&mut Rng::new(3), 5, 0, |_| 1.0) {
            check(&m, &vec![vec![]; 5], "no columns");
        }
        assert!(Mat::zeros(5, 64).matvecs(&[[0.0; 64]; 0]).is_empty());
        assert_eq!(products(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]], None, &[[1.0, 10.0], [0.0, 1.0]]), [[21.0, 43.0, 65.0], [2.0, 4.0, 6.0]]);
    }

    #[test]
    #[should_panic(expected = "a vector for a matrix [2, 64]")]
    fn a_vector_of_another_length_is_a_mistake() {
        Mat::zeros(2, 64).matvec(&[0.0; 63]);
    }
}

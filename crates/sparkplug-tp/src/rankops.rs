//! CPU reference of the operations a rank view cuts: a dense projection split by output rows
//! or by input columns, the latent MoE with its router on both ranks and its experts split
//! along the hidden dimension or by expert, and the head split by vocabulary.
//!
//! Every operation exists twice: as the plain single-rank computation, and as what one rank
//! computes at TP = 2, with the partial sums meeting in [`Collectives`]. The parity tests of
//! the crate compare the two. What they can promise depends on one thing, the order of the
//! FP32 additions, which [`SumOrder`] makes explicit:
//!
//! - a split by **rows** changes no order: a row is one rank's sum. Bit-exact.
//! - a split by **columns** adds two half sums. That equals the single-rank result bit for
//!   bit *iff* the single rank also forms the row as (first half) + (second half) — a pairwise
//!   reduction whose root is the rank boundary ([`Reduction::Pairwise`]). Against one
//!   left-to-right sum, and against the left-to-right in-block reduction of K03 as built
//!   ([`Reduction::Sequential`], more than two column ranges), it differs by rounding only,
//!   within [`reorder_bound`].
//! - the head merges candidates, it adds nothing: bit-exact, ties included.
use crate::collective::Collectives;
use crate::rankview::MoeSplit;
use crate::TpError;
use std::cmp::Ordering;
use std::ops::Range;
use std::time::Duration;

/// SplitMix64: the deterministic source of the synthetic weights and inputs.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in [−1, 1), a multiple of 2⁻²³.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// A value whose magnitude spans twelve binades, so that the order of a sum shows in its bits.
    pub fn wide(&mut self) -> f32 {
        self.unit() * 2f32.powi(self.below(12) as i32 - 6)
    }

    pub fn vector(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }

    pub fn wide_vector(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.wide()).collect()
    }
}

/// A dense row-major matrix `[rows, cols]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f32>,
}

impl Matrix {
    pub fn random(rows: usize, cols: usize, rng: &mut Rng, scale: f32) -> Matrix {
        Matrix { rows, cols, values: rng.vector(rows * cols, scale) }
    }

    pub fn wide(rows: usize, cols: usize, rng: &mut Rng) -> Matrix {
        Matrix { rows, cols, values: rng.wide_vector(rows * cols) }
    }

    pub fn row(&self, row: usize) -> &[f32] {
        &self.values[row * self.cols..(row + 1) * self.cols]
    }
}

/// How the sums of the column ranges of one row are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// `((s0 + s1) + s2) + …`: the in-block reduction of K03 as built (`k03_linear.cu`).
    Sequential,
    /// A balanced tree, `(s0 + s1) + (s2 + s3)`, …: its last addition joins the first half of
    /// the ranges to the second, which is where a column split cuts.
    Pairwise,
}

/// How one row sum over `K` columns is formed: `ranges` equal column ranges (the `ksplit` of
/// K03), each summed left to right in FP32, then combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SumOrder {
    pub ranges: usize,
    pub reduction: Reduction,
}

impl SumOrder {
    /// One left-to-right sum over all columns.
    pub const ONE_SUM: SumOrder = SumOrder { ranges: 1, reduction: Reduction::Sequential };
    /// (first half) + (second half): the order a column split produces.
    pub const RANK_ROOT: SumOrder = SumOrder { ranges: 2, reduction: Reduction::Pairwise };

    /// The order one rank uses for its half of the columns: the same ranges, half of them.
    pub fn of_rank(&self) -> SumOrder {
        SumOrder { ranges: (self.ranges / 2).max(1), reduction: self.reduction }
    }

    /// An upper bound on the rounded additions a product passes through on its way into a row
    /// sum over `cols` columns: the height of the summation tree.
    pub fn height(&self, cols: usize) -> usize {
        let combine = match self.reduction {
            Reduction::Sequential => self.ranges,
            Reduction::Pairwise => self.ranges.next_power_of_two().trailing_zeros() as usize,
        };
        cols.div_ceil(self.ranges) + combine
    }

    /// The height of the tree two ranks make of the same row: each half in the order
    /// [`SumOrder::of_rank`], and one more addition.
    pub fn split_height(&self, cols: usize) -> usize {
        self.of_rank().height(cols / 2) + 1
    }

    /// Whether two half sums added once reproduce this order bit for bit.
    pub fn splits_exactly(&self) -> bool {
        self.ranges >= 2 && self.ranges.is_power_of_two() && (self.reduction == Reduction::Pairwise || self.ranges == 2)
    }
}

fn combine(sums: &[f32], reduction: Reduction) -> f32 {
    match (reduction, sums.len()) {
        (_, 0) => 0.0,
        (Reduction::Pairwise, 1) => sums[0],
        (Reduction::Pairwise, n) => combine(&sums[..n / 2], reduction) + combine(&sums[n / 2..], reduction),
        (Reduction::Sequential, _) => sums.iter().fold(0.0, |sum, &s| sum + s),
    }
}

/// `Σ w[k] · x[k]` in the order `order`. Every range starts from +0, so no sum is ever −0.
pub fn dot(w: &[f32], x: &[f32], order: SumOrder) -> f32 {
    assert_eq!(w.len(), x.len());
    assert!(order.ranges >= 1 && w.len() % order.ranges == 0, "{} columns in {} ranges", w.len(), order.ranges);
    let per = w.len() / order.ranges;
    let mut sums = [0f32; 16];
    assert!(order.ranges <= sums.len());
    for (range, sum) in sums[..order.ranges].iter_mut().enumerate() {
        for k in range * per..(range + 1) * per {
            *sum += w[k] * x[k];
        }
    }
    combine(&sums[..order.ranges], order.reduction)
}

/// `Σ |w[k] · x[k]|` of the FP32 products, in FP64: what a bound on a reordered sum scales with.
pub fn abs_dot(w: &[f32], x: &[f32]) -> f64 {
    w.iter().zip(x).map(|(&w, &x)| (w * x).abs() as f64).sum()
}

/// `γ_n = n·u ÷ (1 − n·u)` with `u = 2⁻²⁴`, the unit roundoff of FP32 (Higham, *Accuracy and
/// Stability of Numerical Algorithms*, 2nd ed., lemma 3.1). The lemma holds while `n·u < 1`; from
/// there on nothing bounds the error, and `γ_n` is infinite.
pub fn gamma(n: usize) -> f64 {
    let nu = n as f64 * 2f64.powi(-24);
    if nu < 1.0 {
        nu / (1.0 - nu)
    } else {
        f64::INFINITY
    }
}

/// A bound on `|a − b|` for two FP32 sums of the same terms whose summation trees have
/// heights `height_a` and `height_b`: each differs from the exact sum by at most
/// `γ_height · Σ|term|` (Higham §4.2), and the last factor makes up for `abs_sum` being
/// itself a rounded FP64 sum.
pub fn reorder_bound(height_a: usize, height_b: usize, abs_sum: f64) -> f64 {
    (gamma(height_a) + gamma(height_b)) * abs_sum * (1.0 + 1e-9)
}

/// Distance of two FP32 values in units in the last place: representable values from one to the
/// other. 0 for the same value (and for +0 and −0); `u64::MAX` if either is a NaN.
pub fn ulps(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    // The bits as a position on the number line.
    let position = |v: f32| if v.to_bits() >> 31 == 0 { v.to_bits() as i64 } else { -((v.to_bits() & 0x7fff_ffff) as i64) };
    (position(a) - position(b)).unsigned_abs()
}

/// How far two computations of the same FP32 values are apart.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Drift {
    pub values: usize,
    /// Values with the same bits.
    pub identical: usize,
    pub max_ulps: u64,
    /// The largest `|a − b|` as a share of the bound it was held against (0 without a bound).
    pub max_of_bound: f64,
    /// `‖a − b‖₂ ÷ ‖a‖₂`, the `rel` of CUDA_KERNELS.md §6.1 with `a` as the reference; after a
    /// merge, the largest of the merged.
    pub rel: f64,
}

impl Drift {
    /// Compares `a` and `b` value by value; `bounds`, if given, holds a bound on each `|a − b|`.
    ///
    /// A NaN is no distance from the same NaN and an infinite one from anything else, so one that only
    /// one of the two computations has is over every bound. So is a value whose bound is a NaN.
    pub fn of(a: &[f32], b: &[f32], bounds: Option<&[f64]>) -> Drift {
        assert_eq!(a.len(), b.len());
        // `f64::max` would drop a NaN, and with it the worst value there is.
        let far = |distance: f64| if distance.is_nan() { f64::INFINITY } else { distance };
        let mut drift = Drift { values: a.len(), ..Drift::default() };
        let (mut gap2, mut ref2) = (0f64, 0f64);
        for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
            drift.identical += (a.to_bits() == b.to_bits()) as usize;
            drift.max_ulps = drift.max_ulps.max(ulps(a, b));
            // Two infinities of one sign are equal too, and their difference is a NaN.
            let gap = if a == b || a.to_bits() == b.to_bits() { 0.0 } else { far((a as f64 - b as f64).abs()) };
            gap2 += gap * gap;
            ref2 += a as f64 * a as f64;
            if let Some(bounds) = bounds {
                drift.max_of_bound = drift.max_of_bound.max(if gap == 0.0 { 0.0 } else { far(gap / bounds[i]) });
            }
        }
        drift.rel = if gap2 == 0.0 { 0.0 } else { far((gap2 / ref2).sqrt()) };
        drift
    }

    pub fn merge(self, other: Drift) -> Drift {
        Drift {
            values: self.values + other.values,
            identical: self.identical + other.identical,
            max_ulps: self.max_ulps.max(other.max_ulps),
            max_of_bound: self.max_of_bound.max(other.max_of_bound),
            rel: self.rel.max(other.rel),
        }
    }

    pub fn is_exact(&self) -> bool {
        self.identical == self.values
    }
}

/// Rank `rank`'s half of `n` units: the first half on rank 0.
pub fn half(rank: usize, n: usize) -> Range<usize> {
    rank * n / 2..(rank + 1) * n / 2
}

/// `y = W·x` on one rank.
pub fn gemv(m: &Matrix, x: &[f32], order: SumOrder) -> Vec<f32> {
    gemv_rows(m, x, 0..m.rows, order)
}

/// A split by output rows: the rows `rows` of `y = W·x`, each one whole sum.
pub fn gemv_rows(m: &Matrix, x: &[f32], rows: Range<usize>, order: SumOrder) -> Vec<f32> {
    rows.map(|row| dot(m.row(row), x, order)).collect()
}

/// A split by input columns: the partial sum of every row over the columns `cols`; `x` holds
/// the inputs of those columns only.
pub fn gemv_columns(m: &Matrix, x: &[f32], cols: Range<usize>, order: SumOrder) -> Vec<f32> {
    assert_eq!(x.len(), cols.len());
    (0..m.rows).map(|row| dot(&m.row(row)[cols.clone()], x, order)).collect()
}

/// `clamped_relu2(v, 16)`: the activation of every feed-forward hidden unit of the model.
pub fn relu2(v: f32) -> f32 {
    let clamped = v.clamp(0.0, 16.0);
    clamped * clamped
}

/// Rounds to BF16, to nearest even: what the consuming K02 stores of a sum (ADR-009).
pub fn to_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 {
        return v;
    }
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// RMSNorm with a weight: `x · rsqrt(mean(x²) + 1e-5) · weight`, one left-to-right sum.
pub fn rms_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean = x.iter().fold(0f32, |sum, &v| sum + v * v) / x.len() as f32;
    let scale = 1.0 / (mean + 1e-5).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect()
}

/// The two-matrix feed-forward network `y = W2 · relu2(W1 · x)` on one rank. The dense MLP and
/// the shared expert have this shape, and so has a routed expert.
pub fn ffn(w1: &Matrix, w2: &Matrix, x: &[f32], order: SumOrder) -> Vec<f32> {
    let hidden: Vec<f32> = gemv(w1, x, SumOrder::ONE_SUM).into_iter().map(relu2).collect();
    gemv(w2, &hidden, order)
}

/// What rank `rank` computes of it: its half of the hidden units — rows of `w1`, columns of
/// `w2` — and with them a partial sum of every output row.
pub fn ffn_rank(w1: &Matrix, w2: &Matrix, x: &[f32], rank: usize, order: SumOrder) -> Vec<f32> {
    let units = half(rank, w1.rows);
    let hidden: Vec<f32> = gemv_rows(w1, x, units.clone(), SumOrder::ONE_SUM).into_iter().map(relu2).collect();
    gemv_columns(w2, &hidden, units, order.of_rank())
}

/// Sizes of a latent MoE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeShape {
    pub d_model: usize,
    pub experts: usize,
    pub top_k: usize,
    pub latent: usize,
    pub hidden: usize,
}

/// A latent MoE with synthetic weights: router, latent projections, routed experts, shared expert.
#[derive(Debug, Clone)]
pub struct Moe {
    pub shape: MoeShape,
    pub gate: Matrix,
    pub bias: Vec<f32>,
    pub latent_down: Matrix,
    pub latent_norm: Vec<f32>,
    pub latent_up: Matrix,
    pub w1: Vec<Matrix>,
    pub w2: Vec<Matrix>,
    pub shared_w1: Matrix,
    pub shared_w2: Matrix,
    pub routed_scale: f32,
}

impl Moe {
    pub fn random(shape: MoeShape, rng: &mut Rng) -> Moe {
        let MoeShape { d_model: d, experts, latent, hidden, .. } = shape;
        let scale = |fan_in: usize| 2.0 / (fan_in as f32).sqrt();
        Moe {
            shape,
            gate: Matrix::random(experts, d, rng, scale(d)),
            bias: rng.vector(experts, 0.05),
            latent_down: Matrix::random(latent, d, rng, scale(d)),
            latent_norm: (0..latent).map(|_| 1.0 + 0.25 * rng.unit()).collect(),
            latent_up: Matrix::random(d, latent, rng, scale(latent)),
            w1: (0..experts).map(|_| Matrix::random(hidden, latent, rng, scale(latent))).collect(),
            w2: (0..experts).map(|_| Matrix::random(latent, hidden, rng, scale(hidden))).collect(),
            shared_w1: Matrix::random(hidden, d, rng, scale(d)),
            shared_w2: Matrix::random(d, hidden, rng, scale(hidden)),
            routed_scale: 3.16,
        }
    }
}

/// One route of a row: an expert and its weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    pub expert: u32,
    pub weight: f32,
}

/// The router of K05 without pruning: `key = σ(gate·x) + bias`, the `top_k` largest keys in the
/// order of [`ranks_before`] (a tie goes to the lower expert id, and a key that is a NaN comes
/// last), weights `σ(gate·x)` normalised to 1 and scaled. Both ranks run it on the same bits and
/// get the same routes.
pub fn route(moe: &Moe, x_shortcut: &[f32]) -> Vec<Route> {
    let sigmoid: Vec<f32> = gemv(&moe.gate, x_shortcut, SumOrder::ONE_SUM).into_iter().map(|logit| 1.0 / (1.0 + (-logit).exp())).collect();
    let keys: Vec<f32> = (0..moe.shape.experts).map(|e| sigmoid[e] + moe.bias[e]).collect();
    let best: Vec<u32> = top_candidates(&keys, 0, moe.shape.top_k).iter().map(|c| c.token).collect();
    let mass = best.iter().fold(0f32, |sum, &e| sum + sigmoid[e as usize]);
    best.into_iter().map(|expert| Route { expert, weight: sigmoid[expert as usize] / mass * moe.routed_scale }).collect()
}

/// Dispatch: the distinct experts of a window in ascending id order, each with the
/// `(row, slot)` pairs routed to it — the `Groups` of K05.
pub fn dispatch(routes: &[Vec<Route>]) -> Vec<(u32, Vec<(usize, usize)>)> {
    let mut groups: Vec<(u32, Vec<(usize, usize)>)> = Vec::new();
    for (row, row_routes) in routes.iter().enumerate() {
        for (slot, route) in row_routes.iter().enumerate() {
            match groups.binary_search_by_key(&route.expert, |g| g.0) {
                Ok(at) => groups[at].1.push((row, slot)),
                Err(at) => groups.insert(at, (route.expert, vec![(row, slot)])),
            }
        }
    }
    groups
}

/// The rank that computes a whole expert under an expert-parallel split, or `None` when every
/// expert is cut along its hidden dimension and belongs to both.
pub fn owner(split: MoeSplit, groups: &[(u32, Vec<(usize, usize)>)], expert: u32) -> Option<usize> {
    match split {
        MoeSplit::Hidden => None,
        MoeSplit::ExpertsById => Some(expert as usize % 2),
        // The position among the distinct experts of the window, which both ranks know.
        MoeSplit::ExpertsBalanced => Some(groups.binary_search_by_key(&expert, |g| g.0).expect("a routed expert is in its window's groups") % 2),
    }
}

/// What a latent MoE gives for a window of rows.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeOut {
    pub routes: Vec<Vec<Route>>,
    /// The sum of the routed experts per row, before the latent norm.
    pub latent: Vec<Vec<f32>>,
    /// The block's update per row: `latent_up` plus the shared expert.
    pub update: Vec<Vec<f32>>,
}

/// The routed input of the experts: `latent_down · x_shortcut`. Not split: both ranks compute it.
fn latent_in(moe: &Moe, x_shortcut: &[f32]) -> Vec<f32> {
    gemv(&moe.latent_down, x_shortcut, SumOrder::ONE_SUM)
}

/// The latent MoE on one rank, every sum left to right: the reference a TP = 1 engine is.
pub fn moe_reference(moe: &Moe, shortcut: &[Vec<f32>], ffn_in: &[Vec<f32>]) -> MoeOut {
    let routes: Vec<Vec<Route>> = shortcut.iter().map(|x| route(moe, x)).collect();
    let mut latent = Vec::new();
    for (x, row_routes) in shortcut.iter().zip(&routes) {
        let a = latent_in(moe, x);
        let mut sum = vec![0f32; moe.shape.latent];
        // Combine: the slots of the row in slot order.
        for r in row_routes {
            let y = ffn(&moe.w1[r.expert as usize], &moe.w2[r.expert as usize], &a, SumOrder::ONE_SUM);
            sum.iter_mut().zip(&y).for_each(|(s, &y)| *s += y * r.weight);
        }
        latent.push(sum);
    }
    let update = latent.iter().zip(ffn_in).map(|(l, x)| moe_update_reference(moe, l, x)).collect();
    MoeOut { routes, latent, update }
}

/// The second half of the reference, from a given latent sum: norm, `latent_up`, shared
/// expert, their sum.
pub fn moe_update_reference(moe: &Moe, latent: &[f32], ffn_in: &[f32]) -> Vec<f32> {
    let routed = gemv(&moe.latent_up, &rms_norm(latent, &moe.latent_norm), SumOrder::ONE_SUM);
    let shared = ffn(&moe.shared_w1, &moe.shared_w2, ffn_in, SumOrder::ONE_SUM);
    shared.iter().zip(&routed).map(|(&s, &r)| s + r).collect()
}

/// Rank `rank`'s partial of the routed experts' sum for every row of the window.
///
/// With [`MoeSplit::Hidden`] it is the rank's hidden units of every routed expert. With an
/// expert-parallel split it is the whole of the experts the rank owns and nothing of the
/// others. Either way the two partials add up to the latent sum.
pub fn moe_latent_partial(moe: &Moe, split: MoeSplit, routes: &[Vec<Route>], shortcut: &[Vec<f32>], rank: usize) -> Vec<Vec<f32>> {
    let groups = dispatch(routes);
    shortcut
        .iter()
        .zip(routes)
        .map(|(x, row_routes)| {
            let a = latent_in(moe, x);
            let mut sum = vec![0f32; moe.shape.latent];
            for r in row_routes {
                let (w1, w2) = (&moe.w1[r.expert as usize], &moe.w2[r.expert as usize]);
                let y = match owner(split, &groups, r.expert) {
                    None => ffn_rank(w1, w2, &a, rank, SumOrder::RANK_ROOT),
                    Some(o) if o == rank => ffn(w1, w2, &a, SumOrder::ONE_SUM),
                    Some(_) => continue,
                };
                sum.iter_mut().zip(&y).for_each(|(s, &y)| *s += y * r.weight);
            }
            sum
        })
        .collect()
}

/// Rank `rank`'s partial of the update of one row, from the latent sum both ranks hold: its
/// columns of `latent_up` and its hidden units of the shared expert, added on the rank.
pub fn moe_update_partial(moe: &Moe, latent: &[f32], ffn_in: &[f32], rank: usize) -> Vec<f32> {
    let cols = half(rank, moe.shape.latent);
    let normed = rms_norm(latent, &moe.latent_norm);
    let routed = gemv_columns(&moe.latent_up, &normed[cols.clone()], cols, SumOrder::ONE_SUM);
    let shared = ffn_rank(&moe.shared_w1, &moe.shared_w2, ffn_in, rank, SumOrder::RANK_ROOT);
    shared.iter().zip(&routed).map(|(&s, &r)| s + r).collect()
}

/// The two rank views of the latent MoE evaluated in one process and added in rank order: the
/// single-rank computation that TP = 2 must reproduce bit for bit. It is what a TP = 1 kernel
/// would have to compute — every cut sum as (rank 0's part) + (rank 1's part) — for TP = 2 to
/// be bit-identical to it.
pub fn moe_rank_root(moe: &Moe, split: MoeSplit, shortcut: &[Vec<f32>], ffn_in: &[Vec<f32>]) -> MoeOut {
    let routes: Vec<Vec<Route>> = shortcut.iter().map(|x| route(moe, x)).collect();
    let add =
        |a: Vec<Vec<f32>>, b: Vec<Vec<f32>>| -> Vec<Vec<f32>> { a.iter().zip(&b).map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| a + b).collect()).collect() };
    let latent = add(moe_latent_partial(moe, split, &routes, shortcut, 0), moe_latent_partial(moe, split, &routes, shortcut, 1));
    let part = |rank: usize| latent.iter().zip(ffn_in).map(|(l, x)| moe_update_partial(moe, l, x, rank)).collect::<Vec<_>>();
    let update = add(part(0), part(1));
    MoeOut { routes, latent, update }
}

/// The latent MoE on one rank of two: the router and `latent_down` on both, the experts by
/// `split`, two all-reduces — the latent sum at `points.0`, the update at `points.1`.
pub fn moe_rank(
    moe: &Moe,
    split: MoeSplit,
    shortcut: &[Vec<f32>],
    ffn_in: &[Vec<f32>],
    c: &mut Collectives<'_>,
    points: (usize, usize),
    timeout: Duration,
) -> Result<MoeOut, TpError> {
    let rank = c.rank();
    let (rows, latent_dim, d) = (shortcut.len(), moe.shape.latent, moe.shape.d_model);
    let routes: Vec<Vec<Route>> = shortcut.iter().map(|x| route(moe, x)).collect();
    let partial = moe_latent_partial(moe, split, &routes, shortcut, rank).concat();
    let mut latent = vec![0f32; rows * latent_dim];
    c.all_reduce(points.0, &partial, &mut latent, timeout)?;
    let latent: Vec<Vec<f32>> = latent.chunks(latent_dim).map(<[f32]>::to_vec).collect();
    let partial: Vec<f32> = latent.iter().zip(ffn_in).flat_map(|(l, x)| moe_update_partial(moe, l, x, rank)).collect();
    let mut update = vec![0f32; rows * d];
    c.all_reduce(points.1, &partial, &mut update, timeout)?;
    Ok(MoeOut { routes, latent, update: update.chunks(d).map(<[f32]>::to_vec).collect() })
}

/// A stand-in for a GDP mixer: `heads` heads, each with a recurrent state that only the rows of
/// its own head feed, and an output projection over all heads.
///
/// A rank view cuts it the way ADR-009 cuts the GDP mixer: the input rows and the state by
/// head, the output projection by columns. A head's state therefore lives on one rank, and
/// what a rank holds is enough to continue its heads — which is what the mirror of the
/// follower's half to the leader relies on.
#[derive(Debug, Clone)]
pub struct StateMixer {
    pub heads: usize,
    pub head_dim: usize,
    /// `[heads · head_dim, d]`, head-major.
    pub w_in: Matrix,
    /// One decay per head.
    pub decay: Vec<f32>,
    /// `[d, heads · head_dim]`.
    pub w_out: Matrix,
}

impl StateMixer {
    pub fn random(heads: usize, head_dim: usize, d: usize, rng: &mut Rng) -> StateMixer {
        assert!(heads % 2 == 0, "{heads} heads cannot be cut in two");
        let n = heads * head_dim;
        StateMixer {
            heads,
            head_dim,
            w_in: Matrix::random(n, d, rng, 2.0 / (d as f32).sqrt()),
            decay: (0..heads).map(|_| 0.5 + 0.45 * rng.unit().abs()).collect(),
            w_out: Matrix::random(d, n, rng, 2.0 / (n as f32).sqrt()),
        }
    }

    /// Values of the state of all heads.
    pub fn state_len(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The state values of rank `rank`'s heads.
    pub fn rank_state(&self, rank: usize) -> Range<usize> {
        let heads = half(rank, self.heads);
        heads.start * self.head_dim..heads.end * self.head_dim
    }

    /// `state ← decay · state + tanh(w_in · x)` for the heads whose state `state` holds, which
    /// starts at state value `first`.
    fn advance(&self, state: &mut [f32], first: usize, x: &[f32]) {
        let drive = gemv_rows(&self.w_in, x, first..first + state.len(), SumOrder::ONE_SUM);
        for (i, (s, drive)) in state.iter_mut().zip(drive).enumerate() {
            *s = self.decay[(first + i) / self.head_dim] * *s + drive.tanh();
        }
    }

    /// One token on one rank: advances the state of every head and gives the update.
    pub fn step(&self, state: &mut [f32], x: &[f32], order: SumOrder) -> Vec<f32> {
        assert_eq!(state.len(), self.state_len());
        self.advance(state, 0, x);
        gemv(&self.w_out, state, order)
    }

    /// One token on rank `rank` of two: advances the state of its heads, which is all `state`
    /// holds, and gives its partial of the update.
    pub fn step_rank(&self, state: &mut [f32], x: &[f32], rank: usize) -> Vec<f32> {
        let mine = self.rank_state(rank);
        assert_eq!(state.len(), mine.len());
        self.advance(state, mine.start, x);
        gemv_columns(&self.w_out, state, mine, SumOrder::ONE_SUM)
    }
}

/// One candidate of the head: a token and its logit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub token: u32,
    pub logit: f32,
}

/// The order of the head: the higher logit first, and of two equal logits the lower token id.
/// A NaN logit never wins.
pub fn ranks_before(a: &Candidate, b: &Candidate) -> Ordering {
    match (a.logit.is_nan(), b.logit.is_nan()) {
        (true, true) => a.token.cmp(&b.token),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.logit.partial_cmp(&a.logit).unwrap_or(Ordering::Equal).then(a.token.cmp(&b.token)),
    }
}

/// The `k` best candidates among `logits`, whose first entry is token `first_token`, best first.
pub fn top_candidates(logits: &[f32], first_token: u32, k: usize) -> Vec<Candidate> {
    let mut all: Vec<Candidate> = logits.iter().enumerate().map(|(i, &logit)| Candidate { token: first_token + i as u32, logit }).collect();
    all.sort_by(ranks_before);
    all.truncate(k);
    all
}

/// The `k` best of two candidate lists.
pub fn merge_candidates(a: &[Candidate], b: &[Candidate], k: usize) -> Vec<Candidate> {
    let mut all: Vec<Candidate> = a.iter().chain(b).copied().collect();
    all.sort_by(ranks_before);
    all.truncate(k);
    all
}

/// Candidates as the FP32 values an exchange carries: token id, then logit. Token ids are
/// below 2²⁴ (the vocabulary has 262,144) and exact in FP32.
pub fn pack_candidates(candidates: &[Candidate]) -> Vec<f32> {
    candidates
        .iter()
        .flat_map(|c| {
            assert!(c.token < 1 << 24, "token id {} is not exact in FP32", c.token);
            [c.token as f32, c.logit]
        })
        .collect()
}

pub fn unpack_candidates(values: &[f32]) -> Vec<Candidate> {
    values.chunks_exact(2).map(|pair| Candidate { token: pair[0] as u32, logit: pair[1] }).collect()
}

/// The candidates that an exchange brought, if each of them is a token of a vocabulary of `vocab`. The other rank
/// wrote half of them, and the first is the next token: an index into the embeddings. A value that is no such index,
/// because it is damaged or because the ranks do not run the same model, is refused here and not cast into one.
pub fn candidates_of(values: &[f32], vocab: usize) -> Result<Vec<Candidate>, TpError> {
    let candidates = unpack_candidates(values);
    for (pair, c) in values.chunks_exact(2).zip(&candidates) {
        if pair[0] != c.token as f32 || c.token as usize >= vocab {
            return Err(TpError::Protocol(format!("a candidate with token {} came for a vocabulary of {vocab} tokens", pair[0])));
        }
    }
    Ok(candidates)
}

/// The head on one rank: the `k` best candidates of the whole vocabulary.
pub fn head_reference(head: &Matrix, x: &[f32], k: usize) -> Vec<Candidate> {
    top_candidates(&gemv(head, x, SumOrder::ONE_SUM), 0, k)
}

/// The head on one rank of two: the logits of its half of the vocabulary, its `k` best, and a
/// merge of both ranks' candidates gathered at `point`. Each rank keeps as many candidates as
/// one rank would keep in all, so the merge is the single-rank answer whatever the halves hold.
pub fn head_rank(head: &Matrix, x: &[f32], k: usize, c: &mut Collectives<'_>, point: usize, timeout: Duration) -> Result<Vec<Candidate>, TpError> {
    let rows = half(c.rank(), head.rows);
    let mine = top_candidates(&gemv_rows(head, x, rows.clone(), SumOrder::ONE_SUM), rows.start as u32, k.min(rows.len()));
    let theirs = k.min(head.rows - rows.len());
    let mut gathered = vec![0f32; 2 * (mine.len() + theirs)];
    c.all_gather(point, &pack_candidates(&mine), &mut gathered, timeout)?;
    // Rank 0's candidates, then rank 1's: the same list on both ranks, so the same merge.
    Ok(merge_candidates(&candidates_of(&gathered, head.rows)?, &[], k))
}

/// The feed-forward sublayer of a block of the tiny model.
#[derive(Debug, Clone)]
pub enum TinyFfn {
    None,
    Mlp { w1: Matrix, w2: Matrix },
    Moe(Box<Moe>),
}

/// A block of the tiny model: a mixer stand-in — a projection split by rows (the heads), a
/// per-unit activation, a projection split by columns — and a feed-forward sublayer.
#[derive(Debug, Clone)]
pub struct TinyBlock {
    pub mixer_in: Matrix,
    pub mixer_out: Matrix,
    pub ffn: TinyFfn,
}

/// A model small enough to run on a CPU in a test, with every kind of cut of the plan: row
/// and column splits, a latent MoE with its router on both ranks, a head split by vocabulary,
/// and a sampler (greedy) on both ranks that feeds the next step.
#[derive(Debug, Clone)]
pub struct TinyModel {
    pub d_model: usize,
    pub candidates: usize,
    pub embed: Matrix,
    pub blocks: Vec<TinyBlock>,
    pub head: Matrix,
    pub moe_split: MoeSplit,
}

/// Which association the single-rank tiny model uses for the sums a rank view cuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Association {
    /// One left-to-right sum each: a TP = 1 engine as built.
    Sequential,
    /// (Rank 0's part) + (rank 1's part) each: the order TP = 2 produces.
    RankRoot,
}

/// What a run of the tiny model leaves behind.
#[derive(Debug, Clone, PartialEq)]
pub struct TinyRun {
    pub tokens: Vec<u32>,
    /// The candidates of every step, best first.
    pub candidates: Vec<Vec<Candidate>>,
    /// The residual after the last block of the last step.
    pub residual: Vec<f32>,
}

impl TinyModel {
    /// `pattern` as in `params.json`: `M` a mixer, `-` a dense MLP, `E` a latent MoE.
    pub fn random(pattern: &str, d_model: usize, vocab: usize, moe: MoeShape, moe_split: MoeSplit, seed: u64) -> TinyModel {
        let mut rng = Rng::new(seed);
        let scale = |fan_in: usize| 2.0 / (fan_in as f32).sqrt();
        let (mixer_hidden, mlp_hidden) = (2 * d_model, 4 * d_model);
        let mut blocks: Vec<TinyBlock> = Vec::new();
        for c in pattern.chars() {
            match c {
                'M' => blocks.push(TinyBlock {
                    mixer_in: Matrix::random(mixer_hidden, d_model, &mut rng, scale(d_model)),
                    mixer_out: Matrix::random(d_model, mixer_hidden, &mut rng, scale(mixer_hidden)),
                    ffn: TinyFfn::None,
                }),
                '-' => {
                    blocks.last_mut().expect("a mixer first").ffn = TinyFfn::Mlp {
                        w1: Matrix::random(mlp_hidden, d_model, &mut rng, scale(d_model)),
                        w2: Matrix::random(d_model, mlp_hidden, &mut rng, scale(mlp_hidden)),
                    }
                }
                'E' => blocks.last_mut().expect("a mixer first").ffn = TinyFfn::Moe(Box::new(Moe::random(moe, &mut rng))),
                other => panic!("unknown sublayer {other:?}"),
            }
        }
        TinyModel {
            d_model,
            candidates: 8,
            embed: Matrix::random(vocab, d_model, &mut rng, 1.0),
            blocks,
            head: Matrix::random(vocab, d_model, &mut rng, scale(d_model)),
            moe_split,
        }
    }

    /// Exchange points of one step: one per mixer, one per dense MLP, two per latent MoE, one for the head.
    pub fn exchange_points(&self) -> usize {
        1 + self.blocks.iter().map(|b| 1 + matches!(b.ffn, TinyFfn::Mlp { .. }) as usize + 2 * matches!(b.ffn, TinyFfn::Moe(_)) as usize).sum::<usize>()
    }

    /// Values of the largest exchange: the residual width, or the head's candidates.
    pub fn exchange_capacity(&self) -> usize {
        self.d_model.max(2 * self.candidates).max(self.blocks.iter().map(|b| if let TinyFfn::Moe(m) = &b.ffn { m.shape.latent } else { 0 }).max().unwrap_or(0))
    }

    /// The residual write and the read of the next sublayer: add the update, store BF16, norm.
    fn write_read(residual: &mut [f32], update: &[f32]) -> Vec<f32> {
        residual.iter_mut().zip(update).for_each(|(r, &u)| *r = to_bf16(*r + u));
        rms_norm(residual, &vec![1.0; residual.len()])
    }

    /// The single-rank model: `steps` greedy tokens after `prompt`.
    pub fn run(&self, prompt: u32, steps: usize, association: Association) -> TinyRun {
        let order = if association == Association::RankRoot { SumOrder::RANK_ROOT } else { SumOrder::ONE_SUM };
        let mut run = TinyRun { tokens: vec![prompt], candidates: Vec::new(), residual: Vec::new() };
        for _ in 0..steps {
            let mut residual: Vec<f32> = self.embed.row(*run.tokens.last().unwrap() as usize).iter().map(|&v| to_bf16(v)).collect();
            let mut read = Self::write_read(&mut residual, &vec![0.0; self.d_model]);
            for block in &self.blocks {
                // The shortcut read of a latent MoE is taken before the mixer's write.
                let shortcut = read.clone();
                let update = ffn(&block.mixer_in, &block.mixer_out, &read, order);
                read = Self::write_read(&mut residual, &update);
                let update = match (&block.ffn, association) {
                    (TinyFfn::None, _) => continue,
                    (TinyFfn::Mlp { w1, w2 }, _) => ffn(w1, w2, &read, order),
                    (TinyFfn::Moe(moe), Association::Sequential) => moe_reference(moe, &[shortcut], std::slice::from_ref(&read)).update.remove(0),
                    (TinyFfn::Moe(moe), Association::RankRoot) => moe_rank_root(moe, self.moe_split, &[shortcut], std::slice::from_ref(&read)).update.remove(0),
                };
                read = Self::write_read(&mut residual, &update);
            }
            let candidates = match association {
                Association::Sequential => head_reference(&self.head, &read, self.candidates),
                // The same candidates either way; computed here as the two halves merged.
                Association::RankRoot => {
                    let (low, high) = (half(0, self.head.rows), half(1, self.head.rows));
                    let part =
                        |rows: Range<usize>| top_candidates(&gemv_rows(&self.head, &read, rows.clone(), SumOrder::ONE_SUM), rows.start as u32, self.candidates);
                    merge_candidates(&part(low), &part(high), self.candidates)
                }
            };
            run.tokens.push(candidates[0].token);
            run.candidates.push(candidates);
            run.residual = residual;
        }
        run
    }

    /// One rank of two running the same `steps`: every cut sum through an exchange point.
    pub fn run_rank(&self, prompt: u32, steps: usize, c: &mut Collectives<'_>, timeout: Duration) -> Result<TinyRun, TpError> {
        let rank = c.rank();
        let d = self.d_model;
        let mut run = TinyRun { tokens: vec![prompt], candidates: Vec::new(), residual: Vec::new() };
        let mut update = vec![0f32; d];
        for _ in 0..steps {
            let mut point = 0;
            let mut residual: Vec<f32> = self.embed.row(*run.tokens.last().unwrap() as usize).iter().map(|&v| to_bf16(v)).collect();
            let mut read = Self::write_read(&mut residual, &vec![0.0; d]);
            for block in &self.blocks {
                let shortcut = read.clone();
                c.all_reduce(point, &ffn_rank(&block.mixer_in, &block.mixer_out, &read, rank, SumOrder::RANK_ROOT), &mut update, timeout)?;
                point += 1;
                read = Self::write_read(&mut residual, &update);
                match &block.ffn {
                    TinyFfn::None => continue,
                    TinyFfn::Mlp { w1, w2 } => {
                        c.all_reduce(point, &ffn_rank(w1, w2, &read, rank, SumOrder::RANK_ROOT), &mut update, timeout)?;
                        point += 1;
                    }
                    TinyFfn::Moe(moe) => {
                        update = moe_rank(moe, self.moe_split, &[shortcut], std::slice::from_ref(&read), c, (point, point + 1), timeout)?.update.remove(0);
                        point += 2;
                    }
                }
                read = Self::write_read(&mut residual, &update);
            }
            let candidates = head_rank(&self.head, &read, self.candidates, c, point, timeout)?;
            run.tokens.push(candidates[0].token);
            run.candidates.push(candidates);
            run.residual = residual;
        }
        Ok(run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collective::channels;
    use crate::transport::{Fabric, Link};

    const WAIT: Duration = Duration::from_secs(20);

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn the_generator_is_deterministic_and_in_range() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        let values: Vec<f32> = (0..10_000).map(|_| a.unit()).collect();
        assert!(values.iter().all(|v| (-1.0..1.0).contains(v)));
        assert_eq!(bits(&values), bits(&(0..10_000).map(|_| b.unit()).collect::<Vec<_>>()));
        assert_ne!(Rng::new(8).next_u64(), Rng::new(7).next_u64());
        let wide: Vec<f32> = (0..10_000).map(|_| a.wide().abs()).collect();
        let (low, high) = wide.iter().fold((f32::MAX, 0f32), |(l, h), &v| (if v > 0.0 { l.min(v) } else { l }, h.max(v)));
        assert!(high > 16.0 && low < 1e-4, "{low} … {high}");
    }

    #[test]
    fn the_orders_of_a_sum() {
        // 2²⁴ + 1 + 1 + 1 = 16,777,219. FP32 has steps of 2 there, and 2²⁴ + 1 rounds to 2²⁴.
        let (w, x) = ([16_777_216f32, 1.0, 1.0, 1.0], [1f32; 4]);
        // Left to right every 1 is lost.
        assert_eq!(dot(&w, &x, SumOrder::ONE_SUM), 16_777_216.0);
        // Two halves: (2²⁴ + 1) + (1 + 1).
        assert_eq!(dot(&w, &x, SumOrder::RANK_ROOT), 16_777_218.0);
        assert_eq!(dot(&w, &x, SumOrder { ranges: 2, reduction: Reduction::Sequential }), 16_777_218.0, "two ranges have one order");
        // Four ranges of one product: left to right again, or the tree whose root is the middle.
        assert_eq!(dot(&w, &x, SumOrder { ranges: 4, reduction: Reduction::Sequential }), 16_777_216.0);
        assert_eq!(dot(&w, &x, SumOrder { ranges: 4, reduction: Reduction::Pairwise }), 16_777_218.0);
        assert_eq!(SumOrder::ONE_SUM.height(3_072), 3_073);
        assert_eq!(SumOrder { ranges: 8, reduction: Reduction::Sequential }.height(4_096), 520);
        assert_eq!(SumOrder { ranges: 8, reduction: Reduction::Pairwise }.height(4_096), 515);
        assert_eq!(SumOrder { ranges: 8, reduction: Reduction::Pairwise }.of_rank(), SumOrder { ranges: 4, reduction: Reduction::Pairwise });
        assert!(SumOrder::RANK_ROOT.splits_exactly() && SumOrder { ranges: 2, reduction: Reduction::Sequential }.splits_exactly());
        assert!(!SumOrder::ONE_SUM.splits_exactly() && !SumOrder { ranges: 4, reduction: Reduction::Sequential }.splits_exactly());
        // A sum never is −0, whatever the order: every range starts from +0.
        assert_eq!(dot(&[-1.0, -2.0], &[0.0, 0.0], SumOrder::RANK_ROOT).to_bits(), 0);
        assert_eq!(dot(&[-1.0, -2.0], &[0.0, 0.0], SumOrder::ONE_SUM).to_bits(), 0);
    }

    #[test]
    fn the_bound_on_a_reordered_sum_is_higham_s() {
        assert_eq!(gamma(0), 0.0);
        assert!((gamma(1) - 2f64.powi(-24)).abs() < 1e-14);
        assert!((gamma(4_096) - 4_096.0 * 2f64.powi(-24) / (1.0 - 4_096.0 * 2f64.powi(-24))).abs() < 1e-18);
        // 2²⁴ + 1 + 1 + 1: left to right gives 2²⁴, two halves give 2²⁴ + 2. The bound allows 8.
        let (w, x) = ([16_777_216f32, 1.0, 1.0, 1.0], [1f32; 4]);
        assert_eq!(abs_dot(&w, &x), 16_777_219.0);
        let bound = reorder_bound(SumOrder::ONE_SUM.height(4), SumOrder::RANK_ROOT.height(4), abs_dot(&w, &x));
        assert!((dot(&w, &x, SumOrder::RANK_ROOT) - dot(&w, &x, SumOrder::ONE_SUM)) as f64 <= bound && bound < 8.001, "{bound}");
    }

    #[test]
    fn beyond_the_reach_of_the_lemma_nothing_bounds_a_sum() {
        assert!(gamma((1 << 24) - 1) > 1.6e7 && gamma((1 << 24) - 1).is_finite());
        for n in [1 << 24, (1 << 24) + 1, usize::MAX] {
            assert_eq!(gamma(n), f64::INFINITY, "{n} additions");
            assert_eq!(reorder_bound(n, 1, 1.0), f64::INFINITY);
        }
    }

    #[test]
    fn a_value_that_is_no_number_is_over_every_bound() {
        let nan = f32::NAN;
        for (a, b) in [([1.0, nan], [1.0, 2.0]), ([1.0, 2.0], [1.0, nan]), ([1.0, f32::INFINITY], [1.0, f32::NEG_INFINITY]), ([1.0, nan], [1.0, -nan])] {
            let drift = Drift::of(&a, &b, Some(&[0.1, 0.1]));
            assert_eq!((drift.identical, drift.max_of_bound, drift.rel), (1, f64::INFINITY, f64::INFINITY), "{a:?} against {b:?}");
            // It stays, whatever it is merged with and on whichever side.
            let fine = Drift::of(&[1.0], &[1.0], Some(&[0.1]));
            for merged in [drift.merge(fine), fine.merge(drift)] {
                assert_eq!((merged.values, merged.identical, merged.max_of_bound, merged.rel), (3, 2, f64::INFINITY, f64::INFINITY));
            }
        }
        // The same value on both sides is no distance, whatever it is.
        let same = [nan, f32::INFINITY, f32::NEG_INFINITY, 0.0, 3.5];
        let drift = Drift::of(&same, &same, Some(&[0.0; 5]));
        assert!(drift.is_exact() && drift.max_of_bound == 0.0 && drift.rel == 0.0, "{drift:?}");
        let zeros = Drift::of(&[0.0], &[-0.0], Some(&[0.0]));
        assert_eq!((zeros.identical, zeros.max_of_bound, zeros.rel, zeros.max_ulps), (0, 0.0, 0.0, 0));
        // A bound that is no number holds nothing.
        assert_eq!(Drift::of(&[1.0], &[1.5], Some(&[f64::NAN])).max_of_bound, f64::INFINITY);
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn a_norm_with_a_weight_of_another_length_is_refused() {
        let _ = rms_norm(&[1.0, 2.0, 3.0], &[1.0, 1.0]);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(to_bf16(1.0), 1.0);
        // 1 + 2⁻⁸ is half way between two BF16 values: to the even one, 1.
        assert_eq!(to_bf16(1.0 + 2f32.powi(-8)), 1.0);
        assert_eq!(to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 1.0 + 2f32.powi(-6));
        assert_eq!(to_bf16(1.0 + 2f32.powi(-8) + 2f32.powi(-20)), 1.0 + 2f32.powi(-7));
        assert_eq!(to_bf16(-0.3).to_bits() & 0xffff, 0);
        assert!(to_bf16(f32::NAN).is_nan() && to_bf16(f32::INFINITY).is_infinite());
        assert_eq!(relu2(-3.0), 0.0);
        assert_eq!((relu2(3.0), relu2(20.0)), (9.0, 256.0));
    }

    #[test]
    fn the_head_order_is_total_and_breaks_ties_by_token() {
        let logits = [1.0f32, 3.0, 3.0, f32::NAN, -0.0, 0.0, 3.0];
        let top = top_candidates(&logits, 100, 5);
        assert_eq!(top.iter().map(|c| c.token).collect::<Vec<_>>(), [101, 102, 106, 100, 104], "ties to the lower id; −0 equals +0");
        assert!(top_candidates(&logits, 0, 7).last().unwrap().logit.is_nan(), "a NaN never wins");
        let round_trip = unpack_candidates(&pack_candidates(&top));
        assert_eq!(round_trip, top);
        let (a, b) = (top_candidates(&logits[..3], 0, 2), top_candidates(&logits[3..], 3, 2));
        assert_eq!(merge_candidates(&a, &b, 2).iter().map(|c| c.token).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn dispatch_groups_the_routes_by_expert_and_owners_cover_them() {
        let route = |expert| Route { expert, weight: 1.0 };
        let routes = vec![vec![route(9), route(2), route(5)], vec![route(5), route(9), route(4)]];
        let groups = dispatch(&routes);
        assert_eq!(groups, [(2, vec![(0, 1)]), (4, vec![(1, 2)]), (5, vec![(0, 2), (1, 0)]), (9, vec![(0, 0), (1, 1)])]);
        assert_eq!([2, 4, 5, 9].map(|e| owner(MoeSplit::ExpertsById, &groups, e)), [Some(0), Some(0), Some(1), Some(1)]);
        assert_eq!([2, 4, 5, 9].map(|e| owner(MoeSplit::ExpertsBalanced, &groups, e)), [Some(0), Some(1), Some(0), Some(1)]);
        assert_eq!(owner(MoeSplit::Hidden, &groups, 5), None);
    }

    #[test]
    fn the_router_takes_the_top_keys_and_normalises_their_weights() {
        let shape = MoeShape { d_model: 24, experts: 12, top_k: 4, latent: 16, hidden: 32 };
        let mut rng = Rng::new(3);
        let moe = Moe::random(shape, &mut rng);
        let x = rng.vector(24, 1.0);
        let routes = route(&moe, &x);
        assert_eq!(routes.len(), 4);
        let mut experts: Vec<u32> = routes.iter().map(|r| r.expert).collect();
        experts.sort_unstable();
        experts.dedup();
        assert_eq!(experts.len(), 4, "four distinct experts");
        let mass: f32 = routes.iter().map(|r| r.weight).sum();
        assert!((mass - 3.16).abs() < 1e-5, "{mass}");
        assert_eq!(routes, route(&moe, &x), "the same bits give the same routes");
    }

    /// Property: whatever the keys are, NaN included, the routes are the first of the one total order.
    /// With a NaN equal to every number there is none, and a sort may panic or give any order.
    #[test]
    fn a_key_that_is_no_number_is_routed_to_last() {
        let shape = MoeShape { d_model: 8, experts: 64, top_k: 6, latent: 4, hidden: 8 };
        let mut rng = Rng::new(17);
        for round in 0..200u64 {
            let mut moe = Moe::random(shape, &mut rng);
            // Up to 63 of the 64 keys are a NaN, and some of the others are the same.
            moe.bias.iter_mut().for_each(|b| {
                if rng.below(64) < round % 64 {
                    *b = f32::NAN;
                } else if rng.below(4) == 0 {
                    *b = f32::NEG_INFINITY;
                }
            });
            let x = rng.vector(shape.d_model, 1.0);
            let sigmoid: Vec<f32> = gemv(&moe.gate, &x, SumOrder::ONE_SUM).into_iter().map(|logit| 1.0 / (1.0 + (-logit).exp())).collect();
            let mut keys: Vec<(bool, f32, u32)> = (0..64u32).map(|e| (moe.bias[e as usize].is_nan(), sigmoid[e as usize] + moe.bias[e as usize], e)).collect();
            keys.sort_by(|a, b| a.0.cmp(&b.0).then(if a.0 { Ordering::Equal } else { b.1.total_cmp(&a.1) }).then(a.2.cmp(&b.2)));
            let routes = route(&moe, &x);
            assert_eq!(routes.iter().map(|r| r.expert).collect::<Vec<_>>(), keys[..6].iter().map(|k| k.2).collect::<Vec<_>>(), "round {round}");
            assert!(routes.iter().all(|r| r.weight.is_finite()), "round {round}: {routes:?}");
        }
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_router_with_a_bias_too_few_is_refused() {
        let mut rng = Rng::new(29);
        let mut moe = Moe::random(MoeShape { d_model: 8, experts: 8, top_k: 2, latent: 4, hidden: 8 }, &mut rng);
        moe.bias.pop();
        let _ = route(&moe, &rng.vector(8, 1.0));
    }

    /// The halves of an odd vocabulary have different lengths, and either may have fewer tokens than
    /// there are candidates to give.
    #[test]
    fn the_head_on_two_ranks_is_the_head_on_one_for_every_small_vocabulary() {
        let mut rng = Rng::new(23);
        for rows in 1..=9usize {
            for k in [1usize, 2, 4, 5, 12] {
                let mut head = Matrix::random(rows, 6, &mut rng, 1.0);
                if rows > 3 {
                    // Two tokens with one logit, in different halves.
                    let first = head.row(0).to_vec();
                    head.values[(rows - 1) * 6..].copy_from_slice(&first);
                }
                let x = rng.vector(6, 1.0);
                let want = head_reference(&head, &x, k);
                let fabric = Fabric::new(2, channels(1), 2 * k, Link { latency: Duration::ZERO });
                let (zero, one) = std::thread::scope(|scope| {
                    let on = |rank: usize| {
                        let (end, head, x) = (fabric.endpoint(rank), &head, &x);
                        scope.spawn(move || head_rank(head, x, k, &mut Collectives::new(&end, &[2 * k]).unwrap(), 0, WAIT).unwrap())
                    };
                    let (zero, one) = (on(0), on(1));
                    (zero.join().unwrap(), one.join().unwrap())
                });
                assert_eq!(want.len(), k.min(rows));
                assert_eq!((&zero, &one), (&want, &want), "{rows} tokens, {k} candidates");
            }
        }
    }

    /// A candidate of the other rank that is no token of the vocabulary is refused: it would be the next token, and
    /// the row of the embeddings that the next step reads.
    #[test]
    fn a_candidate_that_is_no_token_is_refused_and_not_taken_for_one() {
        let (rows, k) = (8usize, 2usize);
        let head = Matrix::random(rows, 6, &mut Rng::new(5), 1.0);
        let x = Rng::new(6).vector(6, 1.0);
        let said = |token: f32| {
            let fabric = Fabric::new(2, channels(1), 2 * k, Link { latency: Duration::ZERO });
            std::thread::scope(|scope| {
                let (zero, one) = (fabric.endpoint(0), fabric.endpoint(1));
                let (head, x) = (&head, &x);
                let honest = scope.spawn(move || head_rank(head, x, k, &mut Collectives::new(&zero, &[2 * k]).unwrap(), 0, WAIT));
                // The other rank, with the highest logit there is for its first candidate.
                let forged = [token, f32::INFINITY, 5.0, 0.0];
                Collectives::new(&one, &[2 * k]).unwrap().all_gather(0, &forged, &mut [0f32; 8], WAIT).unwrap();
                honest.join().unwrap()
            })
        };
        assert_eq!(said(4.0).unwrap()[0], Candidate { token: 4, logit: f32::INFINITY });
        for (token, shown) in [(8.0, "8"), (1e9, "1000000000"), (-1.0, "-1"), (4.5, "4.5"), (f32::NAN, "NaN"), (f32::INFINITY, "inf")] {
            let want = TpError::Protocol(format!("a candidate with token {shown} came for a vocabulary of 8 tokens"));
            assert_eq!(said(token), Err(want), "{token}");
        }
    }

    /// A tiny model through real exchanges, two threads, every MoE split: both ranks emit the
    /// tokens and hold the residual of the single-rank model in rank-root association.
    #[test]
    fn the_tiny_model_on_two_ranks_is_the_rank_root_model_bit_for_bit() {
        let moe = MoeShape { d_model: 32, experts: 16, top_k: 4, latent: 16, hidden: 32 };
        for split in [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
            let model = TinyModel::random("M-MEMME", 32, 256, moe, split, 11);
            assert_eq!((model.exchange_points(), model.exchange_capacity()), (10, 32));
            let want = model.run(5, 6, Association::RankRoot);
            let fabric = Fabric::new(2, channels(model.exchange_points()), model.exchange_capacity(), Link { latency: Duration::ZERO });
            let runs = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..2)
                    .map(|rank| {
                        let (endpoint, model) = (fabric.endpoint(rank), &model);
                        scope.spawn(move || {
                            let mut c = Collectives::new(&endpoint, &vec![model.exchange_capacity(); model.exchange_points()]).unwrap();
                            model.run_rank(5, 6, &mut c, WAIT).unwrap()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
            });
            for (rank, run) in runs.iter().enumerate() {
                assert_eq!(run.tokens, want.tokens, "{split:?}, rank {rank}");
                assert_eq!(run.candidates, want.candidates, "{split:?}, rank {rank}");
                assert_eq!(bits(&run.residual), bits(&want.residual), "{split:?}, rank {rank}");
            }
            assert_eq!(fabric.puts(), 2 * 6 * 10);
        }
    }
}

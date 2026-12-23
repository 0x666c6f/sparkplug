//! A synthetic LM head and final hidden vectors with heavy-tailed next-token distributions,
//! reproducible from a seed (docs/V2_SHORTLIST_QUANT.md §2.7). Every choice here is an
//! assumption about a model nobody has measured for this purpose; the benchmark prints the
//! quantities a certificate depends on, so that a measurement on NemoChonk-Nano can be set beside
//! them.
//!
//! **Head.** Token ids are frequency ranks of a Zipfian unigram law, `f(i) ∝ 1 / (i + 1)`. A
//! vocabulary row is an isotropic Gaussian vector of norm about 1, made orthogonal to a small
//! *blind* subspace, plus a multiple of the first blind direction that encodes a log-frequency
//! prior. The blind subspace models the directions in which final hidden vectors are large and
//! the head reads almost nothing: a common mean direction and a few high-variance ones.
//!
//! **Context.** A final hidden vector is built so that `targets` tokens, drawn from the unigram
//! law, get the logits `peak − exponent · ln k` for `k = 1, 2, …`: at temperature 1 their
//! probabilities fall as `k^(−exponent)`, a Zipfian next-token distribution. The vector is the
//! shortest one that does it, plus isotropic noise that brings the logits of the other rows to a
//! standard deviation of `bulk_sigma`, plus, for an anisotropic context, a large component in the
//! blind subspace.
use rayon::prelude::*;
use sparkplug_exl3::synth::{normal_at, uniform_at};

use crate::fp::{dot, MAX_LEN};
use crate::head::ExactHead;
use crate::screen::Basis;
use crate::ShortlistError;

/// Shape of the synthetic head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadSpec {
    pub vocab: usize,
    pub dim: usize,
    /// Dimensions of the blind subspace: the mean direction and `blind_rank − 1` others.
    pub blind_rank: usize,
    /// Coordinate of an anisotropic hidden vector along the mean direction.
    pub mean_coordinate: f32,
    /// Logits per unit of log frequency the mean direction gives a row in an anisotropic context:
    /// `prior(i) = slope · (ln(vocab / 2) − ln(i + 1))`, zero for the median token.
    pub prior_slope: f32,
    pub seed: u64,
}

impl HeadSpec {
    /// A blind subspace of 16 dimensions, a mean coordinate of `6·√dim` (three times the norm of
    /// an isotropic context of bulk sigma 2, so that the blind subspace holds about 95 % of the
    /// energy of an anisotropic one), a prior of one logit per unit of log frequency.
    pub fn new(vocab: usize, dim: usize) -> Self {
        HeadSpec { vocab, dim, blind_rank: 16.min(dim / 4).max(1), mean_coordinate: 6.0 * (dim as f32).sqrt(), prior_slope: 1.0, seed: 2026 }
    }
}

/// Shape of a next-token distribution and of the hidden vector behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextSpec {
    pub name: &'static str,
    /// Zipf exponent of the target probabilities at temperature 1.
    pub exponent: f32,
    /// Tokens whose logits are prescribed.
    pub targets: usize,
    /// Logit of the first target.
    pub peak: f32,
    /// Standard deviation the logits of the other rows are brought up to by isotropic noise.
    pub bulk_sigma: f32,
    /// Whether the hidden vector has its component in the blind subspace.
    pub anisotropic: bool,
    /// Standard deviation of the other blind coordinates, as a share of the mean coordinate.
    pub rogue: f32,
}

impl ContextSpec {
    /// One token holds about 92 % of the probability: exponent 4 over 16 targets.
    pub fn peaked() -> Self {
        ContextSpec { name: "peaked", exponent: 4.0, targets: 16, peak: 18.0, bulk_sigma: 2.0, anisotropic: false, rogue: 0.25 }
    }

    /// The first token holds about 61 %: exponent 2 over 64 targets.
    pub fn typical() -> Self {
        ContextSpec { name: "typical", exponent: 2.0, targets: 64, peak: 18.0, bulk_sigma: 2.0, anisotropic: false, rogue: 0.25 }
    }

    /// A heavy tail: exponent 1.2 over 256 targets and a lower peak.
    pub fn flat() -> Self {
        ContextSpec { name: "flat", exponent: 1.2, targets: 256, peak: 14.0, bulk_sigma: 2.0, anisotropic: false, rogue: 0.25 }
    }

    /// The same distribution from a hidden vector with a large component the head is blind to.
    pub fn anisotropic(self) -> Self {
        ContextSpec { anisotropic: true, ..self }
    }
}

/// One synthetic final hidden vector and what it was built for.
#[derive(Debug, Clone, PartialEq)]
pub struct Context {
    pub h: Vec<f32>,
    /// The tokens with prescribed logits, the highest first.
    pub targets: Vec<u32>,
    /// Cosine between the hidden vector and the row of the first target.
    pub cos_top: f64,
    /// Share of the energy of the hidden vector in the blind subspace.
    pub blind_share: f64,
}

/// The synthetic head with what generated it.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthHead {
    pub head: ExactHead,
    spec: HeadSpec,
    blind: Basis,
}

/// What a row has to keep of its square norm, as a share, once the rows before it are taken out of it. Measured on
/// synthetic heads: independent rows keep 2 · 10⁻⁷ and more, dependent ones up to 4 · 10⁻¹⁰ of rounding.
const INDEPENDENT: f64 = 1e-8;

/// Solves `G x = b` for a symmetric positive definite `G` (`n × n`, row-major) by Cholesky. `None` for one that is
/// singular but for rounding: its solution would be nothing else.
fn solve_spd(mut g: Vec<f64>, n: usize, b: &[f64]) -> Option<Vec<f64>> {
    for j in 0..n {
        for i in j..n {
            let mut v = g[i * n + j];
            for k in 0..j {
                v -= g[i * n + k] * g[j * n + k];
            }
            if i == j {
                // Also false for a pivot that is not a number.
                if !(v > INDEPENDENT * g[j * n + j] && v.is_finite()) {
                    return None;
                }
                g[j * n + j] = v.sqrt();
            } else {
                g[i * n + j] = v / g[j * n + j];
            }
        }
    }
    let mut x = b.to_vec();
    for i in 0..n {
        for k in 0..i {
            x[i] -= g[i * n + k] * x[k];
        }
        x[i] /= g[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            x[i] -= g[k * n + i] * x[k];
        }
        x[i] /= g[i * n + i];
    }
    Some(x)
}

impl SynthHead {
    pub fn generate(spec: HeadSpec) -> Result<Self, ShortlistError> {
        let HeadSpec { vocab, dim, blind_rank, mean_coordinate, .. } = spec;
        // Before any value is drawn for a head that would be refused.
        if [vocab, dim].iter().any(|side| !(1..=MAX_LEN).contains(side)) {
            return Err(ShortlistError::Shape(format!("{spec:?}: both sides of a head must be in 1..={MAX_LEN}")));
        }
        if blind_rank == 0 || blind_rank >= dim || !(mean_coordinate > 0.0 && mean_coordinate.is_finite()) {
            return Err(ShortlistError::Shape(format!(
                "{spec:?}: the blind subspace must be smaller than the hidden space, the mean coordinate positive and finite"
            )));
        }
        let blind = Basis::orthonormal((0..(blind_rank * dim) as u64).map(|i| normal_at(spec.seed, 0, i) as f64).collect(), dim)?;
        let scale = 1.0 / (dim as f64).sqrt();
        let mut rows = vec![0f32; vocab * dim];
        rows.par_chunks_exact_mut(dim).enumerate().for_each(|(i, row)| {
            let mut w: Vec<f64> = (0..dim as u64).map(|k| normal_at(spec.seed, 1, i as u64 * dim as u64 + k) as f64 * scale).collect();
            for j in 0..blind.rank() {
                let along = dot(blind.vector(j), &w);
                w.iter_mut().zip(blind.vector(j)).for_each(|(w, &u)| *w -= along * u);
            }
            let prior = Self::prior_of(&spec, i) / spec.mean_coordinate as f64;
            row.iter_mut().zip(&w).zip(blind.vector(0)).for_each(|((out, &w), &u)| *out = (w + prior * u) as f32);
        });
        Ok(SynthHead { head: ExactHead::new(vocab, dim, rows)?, spec, blind })
    }

    fn prior_of(spec: &HeadSpec, token: usize) -> f64 {
        // The rank as a double: the same bits for every id of a head, and a number for any other.
        spec.prior_slope as f64 * ((spec.vocab as f64 / 2.0).ln() - (token as f64 + 1.0).ln())
    }

    pub fn spec(&self) -> &HeadSpec {
        &self.spec
    }

    /// The blind subspace: what a calibration would find first in anisotropic contexts.
    pub fn blind(&self) -> &Basis {
        &self.blind
    }

    /// The logit the mean direction adds to `token` in an anisotropic context.
    pub fn prior(&self, token: usize) -> f64 {
        Self::prior_of(&self.spec, token)
    }

    /// Context number `index` of the stream `spec` describes.
    pub fn context(&self, spec: &ContextSpec, index: u64) -> Result<Context, ShortlistError> {
        let (vocab, dim) = (self.spec.vocab, self.spec.dim);
        let n = spec.targets;
        if n == 0 || n > vocab || n > dim || spec.bulk_sigma.is_nan() || spec.bulk_sigma < 0.0 {
            return Err(ShortlistError::Shape(format!("{n} targets for a head of [{vocab}, {dim}]")));
        }
        let seed = self.spec.seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index.wrapping_add(1));
        // Targets: distinct tokens from the unigram law, by the inverse of its distribution function.
        let mut targets: Vec<u32> = Vec::with_capacity(n);
        let mut draws = 0u64;
        while targets.len() < n {
            let token = (((vocab + 1) as f64).powf(uniform_at(seed, 2, draws) as f64) as usize).clamp(1, vocab) - 1;
            draws += 1;
            // When the head of the law is used up, take the next free id.
            let token = if draws > 64 * n as u64 { (0..vocab as u32).find(|t| !targets.contains(t)).expect("fewer targets than tokens") } else { token as u32 };
            if !targets.contains(&token) {
                targets.push(token);
            }
        }
        let wanted: Vec<f64> = (0..n).map(|k| spec.peak as f64 - spec.exponent as f64 * ((k + 1) as f64).ln()).collect();

        // The part of the hidden vector the head is blind to, but for the prior.
        let mut base = vec![0f64; dim];
        if spec.anisotropic {
            for j in 0..self.blind.rank() {
                let coordinate = self.spec.mean_coordinate as f64 * if j == 0 { 1.0 } else { spec.rogue as f64 * normal_at(seed, 3, j as u64) as f64 };
                base.iter_mut().zip(self.blind.vector(j)).for_each(|(b, &u)| *b += coordinate * u);
            }
        }

        // The shortest correction in the span of the target rows that gives them the wanted logits.
        let rows: Vec<Vec<f64>> = targets.iter().map(|&t| self.head.row(t as usize).iter().map(|&v| v as f64).collect()).collect();
        let gram: Vec<f64> = (0..n * n).into_par_iter().map(|at| dot(&rows[at / n], &rows[at % n])).collect();
        let correction = |from: &[f64]| -> Result<Vec<f64>, ShortlistError> {
            let missing: Vec<f64> = rows.iter().zip(&wanted).map(|(row, &a)| a - dot(row, from)).collect();
            let weights = solve_spd(gram.clone(), n, &missing).ok_or_else(|| ShortlistError::Shape("the target rows are not independent".into()))?;
            let mut r = vec![0f64; dim];
            for (row, &weight) in rows.iter().zip(&weights) {
                r.iter_mut().zip(row).for_each(|(r, &w)| *r += weight * w);
            }
            Ok(r)
        };
        // Isotropic noise fills the hidden vector up to the norm that gives the bulk its sigma.
        let first = correction(&base)?;
        let signal: f64 = first.iter().map(|v| v * v).sum();
        let room = (spec.bulk_sigma as f64).powi(2) * dim as f64 - signal;
        if room > 0.0 {
            let noise: Vec<f64> = (0..dim as u64).map(|k| normal_at(seed, 4, k) as f64).collect();
            let scale = (room / noise.iter().map(|v| v * v).sum::<f64>()).sqrt();
            base.iter_mut().zip(&noise).for_each(|(b, &v)| *b += scale * v);
        }
        let last = correction(&base)?;
        let h: Vec<f32> = base.iter().zip(&last).map(|(&b, &r)| (b + r) as f32).collect();
        if h.iter().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        let norm = h.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
        let top_norm = rows[0].iter().map(|v| v * v).sum::<f64>().sqrt();
        let blind_share = self.blind.energy_share(&h);
        // A hidden vector of zeros has no direction: 0, as its share of the blind subspace is, and not 0 / 0.
        let cos_top = if norm > 0.0 { wanted[0] / (top_norm * norm) } else { 0.0 };
        Ok(Context { h, targets, cos_top, blind_share })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> SynthHead {
        SynthHead::generate(HeadSpec::new(4_096, 256)).unwrap()
    }

    #[test]
    fn rows_are_unit_vectors_blind_to_all_but_the_prior() {
        let synth = small();
        let (head, blind) = (&synth.head, synth.blind());
        assert_eq!((head.vocab(), head.dim(), blind.rank()), (4_096, 256, 16));
        for token in [0usize, 1, 100, 2_047, 4_095] {
            let row: Vec<f64> = head.row(token).iter().map(|&v| v as f64).collect();
            let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 0.15, "row {token} has norm {norm}");
            // Along the mean direction: the prior over the mean coordinate. Along the others: nothing.
            let along = dot(blind.vector(0), &row) * synth.spec().mean_coordinate as f64;
            assert!((along - synth.prior(token)).abs() < 1e-3, "row {token}: prior {along}, expected {}", synth.prior(token));
            assert!((1..16).all(|j| dot(blind.vector(j), &row).abs() < 1e-6));
        }
        // Zero for the median token, ln(vocab / 2) for the most frequent one.
        assert!((synth.prior(0) - (2_048f64).ln()).abs() < 1e-6 && synth.prior(2_047).abs() < 1e-6 && synth.prior(4_095) < 0.0);
        assert!(SynthHead::generate(HeadSpec { blind_rank: 256, ..HeadSpec::new(64, 256) }).is_err());
    }

    #[test]
    fn a_head_that_cannot_be_is_refused_before_it_is_drawn() {
        // The first of these have more values than there are addresses, the last two one row or column too many.
        for (vocab, dim) in [(usize::MAX, 2), (2, usize::MAX), (1 << 40, 1 << 40), (0, 8), (8, 0), (MAX_LEN + 1, 8), (8, MAX_LEN + 1)] {
            let spec = HeadSpec { blind_rank: 1, ..HeadSpec::new(vocab, dim) };
            assert!(matches!(SynthHead::generate(spec), Err(ShortlistError::Shape(_))), "[{vocab}, {dim}]");
        }
        for mean_coordinate in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(SynthHead::generate(HeadSpec { mean_coordinate, ..HeadSpec::new(8, 8) }), Err(ShortlistError::Shape(_))), "{mean_coordinate}");
        }
    }

    #[test]
    fn more_targets_than_the_rows_span_are_refused_and_not_given_other_logits() {
        // The rows leave out the blind subspace, but for its first direction where there is a prior.
        for (prior_slope, span) in [(1.0, 25), (0.0, 24)] {
            let synth = SynthHead::generate(HeadSpec { prior_slope, ..HeadSpec::new(512, 32) }).unwrap();
            for (targets, index) in (1..=32).flat_map(|n| (0..12).map(move |index| (n, index))) {
                let spec = ContextSpec { targets, ..ContextSpec::typical() };
                match synth.context(&spec, index) {
                    Ok(context) => {
                        let logits = synth.head.logits(&context.h);
                        let off = |k: usize| (logits[context.targets[k] as usize] - (spec.peak - spec.exponent * ((k + 1) as f32).ln())).abs();
                        assert!(targets <= span && (0..targets).all(|k| off(k) < 0.01), "slope {prior_slope}, {targets} targets, context {index}");
                    }
                    Err(error) => {
                        assert!(targets > span && error == ShortlistError::Shape("the target rows are not independent".into()), "{targets}: {error}")
                    }
                }
            }
        }
    }

    #[test]
    fn a_context_gives_its_targets_the_logits_of_a_zipfian_distribution() {
        let synth = small();
        // At 256 dimensions four targets leave room for the noise; 64 and 128 need a longer vector than the bulk sigma allows.
        let few = ContextSpec { targets: 4, ..ContextSpec::peaked() };
        for spec in [few, few.anisotropic(), ContextSpec::typical(), ContextSpec { targets: 128, ..ContextSpec::flat() }] {
            let context = synth.context(&spec, 3).unwrap();
            let logits = synth.head.logits(&context.h);
            assert_eq!(context.targets.len(), spec.targets);
            let mut distinct = context.targets.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), spec.targets, "targets are distinct tokens");
            for (k, &token) in context.targets.iter().enumerate() {
                let want = spec.peak - spec.exponent * ((k + 1) as f32).ln();
                assert!((logits[token as usize] - want).abs() < 2e-3, "{}: target {k} has logit {}, wanted {want}", spec.name, logits[token as usize]);
            }
            // The other rows: the prior of an anisotropic context plus a bulk of the asked sigma, or wider when the targets alone need a longer vector.
            let bulk: Vec<f64> = (0..4_096)
                .filter(|t| !context.targets.contains(&(*t as u32)))
                .map(|t| logits[t] as f64 - if spec.anisotropic { synth.prior(t) } else { 0.0 })
                .collect();
            let mean = bulk.iter().sum::<f64>() / bulk.len() as f64;
            let sigma = (bulk.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / bulk.len() as f64).sqrt();
            assert!(mean.abs() < 0.25, "{}: bulk mean {mean}", spec.name);
            if spec.targets == 4 {
                // A hidden vector of norm 2·√256 = 32 outside the blind subspace: the top row at 18 / 32 of it.
                assert!((sigma - 2.0).abs() < 0.2, "{}: bulk sigma {sigma}", spec.name);
                let (low, high) = if spec.anisotropic { (0.10, 0.19) } else { (0.5, 0.7) };
                assert!(context.cos_top > low && context.cos_top < high, "{}: cos {}", spec.name, context.cos_top);
            } else {
                assert!(sigma > 2.2, "{}: bulk sigma {sigma}", spec.name);
            }
            // 16 of 256 dimensions hold about a sixteenth of an isotropic vector, and 95 % of an anisotropic one.
            let (low, high) = if spec.anisotropic { (0.92, 0.97) } else { (0.0, 0.2) };
            assert!(context.blind_share >= low && context.blind_share <= high, "{}: blind share {}", spec.name, context.blind_share);
            assert_eq!(synth.blind().energy_share(&context.h), context.blind_share);
        }
        // Reproducible, and different from one index to the next.
        let (a, b, c) = (
            synth.context(&ContextSpec::typical(), 5).unwrap(),
            synth.context(&ContextSpec::typical(), 5).unwrap(),
            synth.context(&ContextSpec::typical(), 6).unwrap(),
        );
        assert!(a == b && a != c);
        assert!(synth.context(&ContextSpec { targets: 0, ..ContextSpec::typical() }, 0).is_err());
        assert!(synth.context(&ContextSpec { targets: 300, ..ContextSpec::typical() }, 0).is_err(), "more targets than dimensions");
    }

    #[test]
    fn a_hidden_vector_of_zeros_has_no_direction_and_a_token_beyond_the_head_a_prior() {
        let synth = SynthHead::generate(HeadSpec::new(64, 32)).unwrap();
        // One target at a logit of 0 and no noise: the shortest vector that does it is zero. Its cosine with any row is
        // 0 as its share of the blind subspace is, and not 0 / 0.
        let nothing = ContextSpec { name: "nothing", exponent: 1.0, targets: 1, peak: 0.0, bulk_sigma: 0.0, anisotropic: false, rogue: 0.0 };
        let context = synth.context(&nothing, 0).unwrap();
        assert!(context.h.iter().all(|&v| v == 0.0));
        assert_eq!((context.cos_top, context.blind_share), (0.0, 0.0));
        // With a logit to reach, the cosine is what it was.
        let context = synth.context(&ContextSpec { peak: 3.0, ..nothing }, 0).unwrap();
        assert!((context.cos_top - 1.0).abs() < 1e-6, "the vector is along its only target: {}", context.cos_top);
        // The prior falls with the id for as long as there are ids, the last one there is included.
        assert!(synth.prior(usize::MAX) < synth.prior(usize::MAX / 2) && synth.prior(usize::MAX).is_finite());
        assert_eq!(synth.prior(31), 0.0, "the median token of 64");
    }

    #[test]
    fn targets_follow_the_unigram_law() {
        let synth = small();
        // The first target of many contexts: half of them among the 64 most frequent of 4,096 tokens.
        let firsts: Vec<u32> = (0..400).map(|i| synth.context(&ContextSpec { targets: 1, ..ContextSpec::peaked() }, i).unwrap().targets[0]).collect();
        let hot = firsts.iter().filter(|&&t| t < 64).count();
        assert!((hot as f64 / 400.0 - 0.5).abs() < 0.08, "{hot} of 400 first targets are among the 64 most frequent tokens");
        assert!(firsts.iter().any(|&t| t > 2_000), "and the tail is reached");
        // The stream has a context for every number there is.
        assert!(synth.context(&ContextSpec::typical(), u64::MAX).is_ok());
    }

    #[test]
    fn the_solver_solves() {
        let g = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let x = solve_spd(g.clone(), 3, &[1.0, -2.0, 0.5]).unwrap();
        for i in 0..3 {
            let back: f64 = (0..3).map(|k| g[i * 3 + k] * x[k]).sum();
            assert!((back - [1.0, -2.0, 0.5][i]).abs() < 1e-12);
        }
        assert!(solve_spd(vec![1.0, 2.0, 2.0, 1.0], 2, &[1.0, 1.0]).is_none(), "not positive definite");
        // The products of (0.1, 0.2, 0.3), a multiple of it and any vector: singular, but for rounding. Whatever the scale.
        for scale in [1e-100, 1.0, 1e100] {
            let rows = [[0.1, 0.2, 0.3], [0.7, 1.4, 2.1], [0.3, -0.1, 0.9]].map(|row: [f64; 3]| row.map(|v| v * scale));
            let gram = |of: &[usize]| of.iter().flat_map(|&i| of.iter().map(move |&k| dot(&rows[i], &rows[k]))).collect::<Vec<f64>>();
            assert!(solve_spd(gram(&[0, 1]), 2, &[1.0, 1.0]).is_none() && solve_spd(gram(&[2, 0, 1]), 3, &[1.0; 3]).is_none(), "{scale:e}");
            assert!(solve_spd(gram(&[0, 2]), 2, &[1.0, 1.0]).is_some(), "{scale:e}");
        }
        assert!(
            solve_spd(vec![f64::NAN], 1, &[1.0]).is_none() && solve_spd(vec![f64::INFINITY], 1, &[1.0]).is_none() && solve_spd(vec![0.0], 1, &[1.0]).is_none()
        );
    }
}

//! Goodness-of-fit arithmetic: Pearson's χ² with its p-value, and the total-variation distance.
//!
//! The crate's claim about verification is statistical — the emitted tokens follow the trunk's
//! distribution — so the tests need a way to say "these counts are consistent with those
//! probabilities". A device implementation of the same rules is held to the same arithmetic.

/// `ln Γ(x)` for `x > 0` (Lanczos, g = 7, 9 terms).
pub fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularized upper incomplete gamma function `Q(a, x) = Γ(a, x) ÷ Γ(a)`, and at `a = 0` its limit.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if a <= 0.0 || x.is_infinite() {
        return 0.0;
    }
    let front = (-x + a * x.ln() - ln_gamma(a)).exp();
    if x < a + 1.0 {
        // Series for P(a, x).
        let (mut ap, mut del) = (a, 1.0 / a);
        let mut sum = del;
        for _ in 0..100_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (1.0 - sum * front).clamp(0.0, 1.0)
    } else {
        // Continued fraction for Q(a, x), modified Lentz.
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (front * h).clamp(0.0, 1.0)
    }
}

/// Pearson's statistic `Σ (observed − expected)² ÷ expected`. A cell that cannot occur
/// (`expected = 0`) and did makes it infinite, and so does an expectation below 0 or that is no number,
/// observed or not: nothing fits it.
pub fn chi_square(observed: &[u64], expected: &[f64]) -> f64 {
    assert_eq!(observed.len(), expected.len());
    let mut stat = 0.0;
    for (&o, &e) in observed.iter().zip(expected) {
        if e > 0.0 {
            stat += (o as f64 - e).powi(2) / e;
        } else if o > 0 || e != 0.0 {
            return f64::INFINITY;
        }
    }
    stat
}

/// The probability that a χ² variate with `dof` degrees of freedom exceeds `stat`.
pub fn chi_square_p(stat: f64, dof: f64) -> f64 {
    gamma_q(dof / 2.0, stat / 2.0)
}

/// `½ Σ |observed ÷ n − p|`: the total-variation distance between counts and a distribution.
pub fn total_variation(observed: &[u64], probs: &[f64]) -> f64 {
    assert_eq!(observed.len(), probs.len());
    let n: u64 = observed.iter().sum();
    if n == 0 {
        return 0.0;
    }
    0.5 * observed.iter().zip(probs).map(|(&o, &p)| (o as f64 / n as f64 - p).abs()).sum::<f64>()
}

/// A test of counts against the probabilities they are claimed to follow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// Samples.
    pub n: u64,
    /// Pearson's statistic over the cells that were not pooled, plus the pooled cell.
    pub stat: f64,
    /// Degrees of freedom: cells after pooling, minus one.
    pub dof: f64,
    /// The p-value of `stat`.
    pub p: f64,
    /// Total-variation distance over all cells, unpooled.
    pub tv: f64,
}

/// Tests `observed` against `probs`. Cells whose expected count is under `min_expected` are pooled
/// into one, because Pearson's statistic is χ² only where expected counts are not small. A cell that
/// cannot occur is in no pool: if it did, the statistic is infinite, as in [`chi_square`], and so it is of a
/// probability that is none.
pub fn fit(observed: &[u64], probs: &[f64], min_expected: f64) -> Fit {
    assert_eq!(observed.len(), probs.len());
    let n: u64 = observed.iter().sum();
    let (mut stat, mut cells) = (0.0f64, 0usize);
    let (mut pooled_o, mut pooled_e) = (0u64, 0.0f64);
    for (&o, &p) in observed.iter().zip(probs) {
        let e = n as f64 * p;
        if e > 0.0 && e >= min_expected {
            stat += (o as f64 - e).powi(2) / e;
            cells += 1;
        } else if e > 0.0 {
            pooled_o += o;
            pooled_e += e;
        } else if o > 0 || e != 0.0 {
            stat = f64::INFINITY;
        }
    }
    if pooled_e > 0.0 {
        stat += (pooled_o as f64 - pooled_e).powi(2) / pooled_e;
        cells += 1;
    } else if pooled_o > 0 {
        stat = f64::INFINITY;
    }
    let dof = cells.saturating_sub(1).max(1) as f64;
    Fit { n, stat, dof, p: chi_square_p(stat, dof), tv: total_variation(observed, probs) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_and_chi_square_tables() {
        assert!((ln_gamma(1.0)).abs() < 1e-13 && (ln_gamma(5.0) - 24f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
        // Q(1, x) = e^(−x).
        for x in [0.1f64, 1.0, 3.0, 20.0] {
            assert!((gamma_q(1.0, x) - (-x).exp()).abs() < 1e-13, "Q(1, {x})");
        }
        // Upper 5 % points of χ² (any table): 1 → 3.841, 10 → 18.307, 100 → 124.342; 1 % of 30 → 50.892.
        for (dof, stat, p) in [(1.0, 3.841_459, 0.05), (10.0, 18.307_038, 0.05), (100.0, 124.342_113, 0.05), (30.0, 50.892_181, 0.01)] {
            assert!((chi_square_p(stat, dof) - p).abs() < 1e-6, "dof {dof}: {}", chi_square_p(stat, dof));
        }
        assert!(chi_square_p(0.0, 5.0) == 1.0 && chi_square_p(f64::INFINITY, 5.0) == 0.0);
        // Far tails stay finite and ordered.
        assert!(chi_square_p(400.0, 10.0) < 1e-70 && chi_square_p(400.0, 10.0) > 0.0);
    }

    #[test]
    fn a_fit_separates_a_fair_die_from_a_loaded_one() {
        let fair = [1.0 / 6.0; 6];
        let mut rng = crate::rng::SplitMix64(7);
        let mut counts = [0u64; 6];
        for _ in 0..60_000 {
            counts[rng.below(6) as usize] += 1;
        }
        let f = fit(&counts, &fair, 5.0);
        assert!(f.p > 1e-3 && f.tv < 0.01 && f.dof == 5.0, "{f:?}");
        // The same counts against a die that favours one face by one point in a hundred.
        let loaded = [0.176_666_666_7, 0.156_666_666_7, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];
        let g = fit(&counts, &loaded, 5.0);
        assert!(g.p < 1e-9, "{g:?}");
        // A face that cannot come up and did.
        assert!(fit(&[5, 5], &[1.0, 0.0], 5.0).stat.is_infinite() && fit(&[5, 5], &[1.0, 0.0], 5.0).p == 0.0);
        assert_eq!(chi_square(&[10, 20], &[15.0, 15.0]), 50.0 / 15.0);
        assert!((total_variation(&[10, 30], &[0.5, 0.5]) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn small_cells_are_pooled() {
        // Three cells of expectation 0.5 become one of 1.5 next to two large ones: 2 degrees of freedom.
        let probs = [0.4985, 0.4985, 0.001, 0.001, 0.001];
        let f = fit(&[250, 249, 1, 0, 0], &probs, 5.0);
        assert_eq!((f.n, f.dof), (500, 2.0));
        assert!(f.p > 0.5, "{f:?}");
    }

    /// Pooled with a rare cell, one that cannot occur would pass for it: here the two together come up as
    /// often as the rare one should.
    #[test]
    fn a_cell_that_cannot_occur_is_not_pooled() {
        let probs = [0.5, 508.0 / 1_024.0, 4.0 / 1_024.0, 0.0];
        let rare = fit(&[512, 508, 4, 0], &probs, 5.0);
        assert_eq!((rare.stat, rare.dof, rare.p), (0.0, 2.0, 1.0));
        let impossible = fit(&[512, 508, 3, 1], &probs, 5.0);
        assert!(impossible.stat.is_infinite() && impossible.p == 0.0, "{impossible:?}");
        // Where no cell is pooled, one that cannot occur and did not adds nothing.
        assert_eq!(fit(&[7, 0], &[1.0, 0.0], 0.0).stat, 0.0);
    }

    /// Residuals that were normalized wrong are NaN or less than nothing. Counts do not follow such a model, and a
    /// test must not find that they do because nobody drew the token.
    #[test]
    fn nothing_fits_a_probability_that_is_none() {
        for broken in [f64::NAN, -0.1] {
            for drawn in [0, 1] {
                assert_eq!(chi_square(&[10, drawn], &[10.0, broken]), f64::INFINITY, "{broken}, drawn {drawn} times");
                for min_expected in [0.0, 5.0] {
                    let f = fit(&[100, drawn], &[1.0, broken], min_expected);
                    assert_eq!((f.stat, f.p), (f64::INFINITY, 0.0), "{broken}, drawn {drawn} times");
                }
            }
        }
        // Of one cell there is no degree of freedom. What could not be is as unlikely then, and what had to be as sure.
        assert_eq!([0.0, 1.0].map(|dof| [f64::INFINITY, 0.0].map(|stat| chi_square_p(stat, dof))), [[0.0, 1.0]; 2]);
    }
}

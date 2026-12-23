//! The arithmetic of the reports: means, sample standard deviations, percentiles, the exact
//! McNemar test the baseline's GSM8K pairing used, and the study's rule for calling a throughput
//! difference a win or a regression.
use serde_json::{json, Value};

pub fn mean(xs: &[f64]) -> Option<f64> {
    (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64)
}

/// The sample standard deviation (divisor n − 1), as Python's `statistics.stdev`; `None` below two values.
pub fn sample_sd(xs: &[f64]) -> Option<f64> {
    if xs.len() < 2 {
        return None;
    }
    let m = mean(xs)?;
    Some((xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64).sqrt())
}

/// The `p`-th percentile (0 ≤ p ≤ 100) with linear interpolation between the closest ranks:
/// rank `p/100 · (n − 1)` of the sorted values, numpy's default (`method="linear"`), which is what
/// vLLM's serving benchmark reports. Values that are not finite are left out.
pub fn percentile(xs: &[f64], p: f64) -> Option<f64> {
    let mut s: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() || p.is_nan() {
        return None;
    }
    s.sort_by(f64::total_cmp);
    let rank = (p.clamp(0.0, 100.0) / 100.0) * (s.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    Some(s[lo] + (s[hi] - s[lo]) * (rank - lo as f64))
}

/// A distribution as the reports show it.
#[derive(Debug, Clone, PartialEq)]
pub struct Dist {
    pub n: usize,
    pub mean: f64,
    pub sd: Option<f64>,
    pub min: f64,
    pub max: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
}

impl Dist {
    pub fn of(xs: &[f64]) -> Option<Dist> {
        let v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
        Some(Dist {
            n: v.len(),
            mean: mean(&v)?,
            sd: sample_sd(&v),
            min: v.iter().copied().fold(f64::INFINITY, f64::min),
            max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            p50: percentile(&v, 50.0)?,
            p95: percentile(&v, 95.0)?,
            p99: percentile(&v, 99.0)?,
        })
    }

    pub fn json(&self) -> Value {
        json!({"n": self.n, "mean": self.mean, "sd": self.sd, "min": self.min, "max": self.max, "p50": self.p50, "p95": self.p95, "p99": self.p99})
    }

    /// Reads back what [`Dist::json`] wrote.
    pub fn from_json(v: &Value) -> Option<Dist> {
        let f = |k: &str| v[k].as_f64();
        Some(Dist {
            n: v["n"].as_u64()? as usize,
            mean: f("mean")?,
            sd: f("sd"),
            min: f("min")?,
            max: f("max")?,
            p50: f("p50")?,
            p95: f("p95")?,
            p99: f("p99")?,
        })
    }
}

/// The exact two-sided McNemar test on the discordant pairs `b` and `c`: twice the smaller
/// binomial tail at p = ½, capped at one — the formula of the baseline's pairing
/// (`min(1, 2 · Σ_{k ≤ min(b,c)} C(n, k) / 2^n)`, n = b + c). Summed in log space, so it stays
/// finite far beyond the 300 items of GSM8K-300.
pub fn mcnemar_exact(b: u64, c: u64) -> f64 {
    let n = b + c;
    let k_max = b.min(c);
    // ln C(n, 0) − n ln 2, then ln C(n, k+1) = ln C(n, k) + ln((n − k) / (k + 1)).
    let mut ln_term = -(n as f64) * std::f64::consts::LN_2;
    let mut sum = 0.0;
    for k in 0..=k_max {
        sum += ln_term.exp();
        ln_term += ((n - k) as f64).ln() - ((k + 1) as f64).ln();
    }
    (2.0 * sum).min(1.0)
}

/// The study's verdict on a throughput difference between a candidate and a same-session control
/// (`STUDY.md` §5, gate G4): a **win** is a mean above the control's by more than 2 % *and* by
/// more than two standard errors of the difference; a **regression** is a mean below it by more
/// than 1 % *and* by more than two standard errors; anything else is **parity**.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Win,
    Parity,
    Regression,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Win => "win",
            Verdict::Parity => "parity",
            Verdict::Regression => "regression",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Difference {
    pub control_mean: f64,
    pub candidate_mean: f64,
    pub diff: f64,
    /// `diff ÷ control_mean`.
    pub rel: f64,
    /// `sqrt(sd_a² / n_a + sd_b² / n_b)`, the standard error of the difference of two independent means.
    pub se: f64,
    pub verdict: Verdict,
}

pub const WIN_REL: f64 = 0.02;
pub const REGRESSION_REL: f64 = 0.01;
pub const SE_MULTIPLE: f64 = 2.0;

/// Needs at least two values on each side (a standard deviation each).
pub fn difference(control: &[f64], candidate: &[f64]) -> Option<Difference> {
    let (ma, mb) = (mean(control)?, mean(candidate)?);
    let (sa, sb) = (sample_sd(control)?, sample_sd(candidate)?);
    let se = (sa * sa / control.len() as f64 + sb * sb / candidate.len() as f64).sqrt();
    let diff = mb - ma;
    let rel = if ma != 0.0 { diff / ma } else { 0.0 };
    let verdict = if rel > WIN_REL && diff > SE_MULTIPLE * se {
        Verdict::Win
    } else if rel < -REGRESSION_REL && -diff > SE_MULTIPLE * se {
        Verdict::Regression
    } else {
        Verdict::Parity
    };
    Some(Difference { control_mean: ma, candidate_mean: mb, diff, rel, se, verdict })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_and_sd_follow_python_statistics() {
        assert_eq!(mean(&[]), None);
        assert_eq!(mean(&[1.0, 2.0, 3.0, 6.0]), Some(3.0));
        assert_eq!(sample_sd(&[5.0]), None);
        // statistics.stdev([174.20, 177.20, 177.68, 173.70, 178.44]) = 2.15 (the study's c4 extra passes).
        let sd = sample_sd(&[174.20, 177.20, 177.68, 173.70, 178.44]).unwrap();
        assert!((sd - 2.1476).abs() < 1e-3, "{sd}");
    }

    #[test]
    fn percentiles_interpolate_as_numpy_does() {
        let v: Vec<f64> = (1..=10).map(f64::from).collect();
        // numpy.percentile(range(1, 11), [50, 95, 99]) = 5.5, 9.55, 9.91.
        assert_eq!(percentile(&v, 50.0), Some(5.5));
        assert!((percentile(&v, 95.0).unwrap() - 9.55).abs() < 1e-12);
        assert!((percentile(&v, 99.0).unwrap() - 9.91).abs() < 1e-12);
        assert_eq!(percentile(&v, 0.0), Some(1.0));
        assert_eq!(percentile(&v, 100.0), Some(10.0));
        assert_eq!(percentile(&[7.0], 99.0), Some(7.0));
        assert_eq!(percentile(&[], 50.0), None);
        assert_eq!(percentile(&[3.0, f64::NAN, 1.0], 50.0), Some(2.0), "non-finite values are left out");
        assert_eq!((percentile(&[f64::NAN, f64::INFINITY], 50.0), Dist::of(&[f64::NAN])), (None, None), "and nothing is left then");
        assert_eq!((percentile(&v, -5.0), percentile(&v, 200.0), percentile(&v, f64::NAN)), (Some(1.0), Some(10.0), None));
        let d = Dist::of(&[4.0, 1.0, 3.0, 2.0]).unwrap();
        assert_eq!((d.n, d.mean, d.min, d.max, d.p50), (4, 2.5, 1.0, 4.0, 2.5));
        assert_eq!(Dist::from_json(&d.json()), Some(d));
    }

    #[test]
    fn mcnemar_matches_the_baselines_pairings() {
        // The vLLM fork at commit f3884eb against production: lost 5, gained 3 -> p = 0.7265625 (evidence/paired.json).
        assert!((mcnemar_exact(5, 3) - 0.7265625).abs() < 1e-12);
        // Stage 1 "turbo": baseline only 9, candidate only 3 -> p = 0.14599609375.
        assert!((mcnemar_exact(9, 3) - 0.14599609375).abs() < 1e-12);
        assert_eq!(mcnemar_exact(0, 0), 1.0);
        assert_eq!(mcnemar_exact(4, 4), 1.0, "capped at one");
        // Symmetric, and small when one side has every discordant pair: 2 / 2^10.
        assert_eq!(mcnemar_exact(3, 9), mcnemar_exact(9, 3));
        assert!((mcnemar_exact(10, 0) - 2.0 / 1024.0).abs() < 1e-15);
        assert!(mcnemar_exact(5000, 5200).is_finite());
    }

    #[test]
    fn the_g4_rule_needs_both_the_margin_and_two_standard_errors() {
        let control = [176.0, 178.0, 177.0, 175.0, 179.0];
        let up = |d: f64| control.iter().map(|x| x + d).collect::<Vec<f64>>();
        assert_eq!(difference(&control, &up(5.0)).unwrap().verdict, Verdict::Win, "+2.8 %, far beyond 2 SE");
        assert_eq!(difference(&control, &up(3.0)).unwrap().verdict, Verdict::Parity, "+1.7 % is under the 2 % margin");
        assert_eq!(difference(&control, &up(-2.5)).unwrap().verdict, Verdict::Regression, "−1.4 %, beyond 2 SE");
        let noisy = [150.0, 210.0, 180.0, 165.0, 195.0];
        assert_eq!(difference(&control, &noisy.map(|x| x + 6.0)).unwrap().verdict, Verdict::Parity, "+5.1 % but within the noise");
        let d = difference(&control, &up(5.0)).unwrap();
        assert!((d.diff - 5.0).abs() < 1e-9 && (d.rel - 5.0 / 177.0).abs() < 1e-12);
        assert_eq!(difference(&[1.0], &[2.0, 3.0]), None, "no standard deviation of one value");
    }
}

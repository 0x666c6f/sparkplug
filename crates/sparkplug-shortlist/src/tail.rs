//! What the vocabulary rows left out weigh, all of them together (docs/V2_SHORTLIST_QUANT.md §2.5).
//!
//! Where neither `min_p` nor `top_k` cuts, a step at a temperature `T > 0` needs the sum of the
//! weights `exp((S_i − best) / T)` of the rows that were not rescored. The screen knows their exact
//! sums `S_i = score_i + x_i` but for errors `x_i`, which it bounds twice:
//!
//! - one by one, `|x_i| ≤ radius_i`. As far as the radii say, every row may be off by its whole
//!   radius at once, so the sum may be `exp(radius / T)` times what the scores say, or a fraction
//!   of it as small;
//! - together, `Σ x_i² ≤ J²` with the joint radius `J` of [`crate::screen::Screen`]. That is a
//!   budget: it pays for the whole radius of a few dozen rows and leaves nothing for the others.
//!
//! [`joint_weight`] bounds the sum under both. Let `t_i = x_i / T`, `ρ_i = radius_i / T`,
//! `β = J / T` and `ω_i = exp((score_i − best) / T)`, so that the sum is `Σ ω_i·exp(t_i)`.
//!
//! **From above.** `(eᵗ − 1 − t) / t²` grows with `t`, so `eᵗ ≤ 1 + t + φ·t²` for every `t ≤ ρ`, where
//! `φ = (e^ρ − 1 − ρ) / ρ²`. As `Σ t_i² ≤ β²`, for every price `λ ≥ 0` of a unit of the budget
//!
//! ```text
//! Σ ω_i·exp(t_i)  ≤  λ·β² + Σ max over |t| ≤ ρ_i of ( ω_i·(1 + t + φ_i·t²) − λ·t² )
//! ```
//!
//! and each maximum has a closed form: at `t = ρ_i` for the rows worth the price, near 0 for the
//! others. Any price gives a bound; a bisection looks for one at which the rows spend the budget,
//! the best there is. At the price 0 this is the bound of the radii alone.
//!
//! **From below.** The exponential is convex: with `A = Σ ω_i` the sum is at least
//! `A·exp(Σ ω_i·t_i / A)`, and `Σ ω_i·t_i ≥ −β·‖ω‖` by Cauchy–Schwarz.
use sparkplug_core::numerics::exp64;

use crate::fp::SLACK;

/// Eight roundings of a single, relative. The sampler takes the quotients `logit / T` and `best / T`,
/// the logit itself and the difference of the two in single precision: three roundings of what the
/// logit is over `T` and two of what the best one is.
const SINGLE: f64 = 1.0 / (1u64 << 21) as f64;
/// Covers what does not scale with the logits: singles below the normal range over the lowest
/// temperature of [`TEMPERATURES`], and the last places of [`exp64`].
const TINY: f64 = 1.0 / (1u64 << 40) as f64;
/// The temperatures the two constants above are good for.
const TEMPERATURES: std::ops::RangeInclusive<f32> = 1e-30..=1e30;
/// `(e^ρ − 1 − ρ) / ρ²` is ½ at 0, `e − 2` at 1, and convex: up to a `ρ` of 1 it is at most `½ + CHORD · ρ`.
const CHORD: f64 = 0.2183;
/// What a sum may be off by where weights or their squares are too small for a double: below 2⁻⁵⁰⁰
/// even for 2²⁰ rows, times a budget of at most 10⁴⁰. Nothing beside the best logit, whose weight is 1.
const UNDERFLOW: f64 = 1e-100;
/// Steps of the bisection for the price, over a range of 2²⁰: they end within 2 % of the best one.
const STEPS: u32 = 10;

/// A row left out: `weight · exp(t)` with `|t| ≤ reach` is at most `weight · (1 + t) + bend · t²`.
struct Row {
    weight: f64,
    reach: f64,
    bend: f64,
}

/// Bounds of the sum of `sparkplug_core::sampler::weight` over `rows`, given as `(score, radius)`,
/// next to a best logit of `best`, if the errors of the scores have a Euclidean norm of at most
/// `joint` together. Every step rounds to the safe side.
///
/// `None` where the joint radius has nothing to say: when it is above 10¹⁰ or no number, at temperatures
/// beyond 10^±30, and beside a row that has no bound of its own, whose radius is infinite, negative or no
/// number.
pub fn joint_weight(rows: impl Iterator<Item = (f64, f64)>, joint: f64, best: f32, temperature: f32) -> Option<(f64, f64)> {
    if !((0.0..=1e10).contains(&joint) && best.is_finite() && TEMPERATURES.contains(&temperature)) {
        return None;
    }
    let (best, t) = (best as f64, temperature as f64);
    let budget = joint / t * (1.0 + SLACK);
    let (mut low, mut low_squares) = (0.0, 0.0);
    let rows: Vec<Row> = rows
        .map(|(score, radius)| {
            let radius = if radius >= 0.0 { radius } else { f64::INFINITY };
            let (center, rounding) = ((score - best) / t, SINGLE * (score.abs() + radius + best.abs()) / t + TINY);
            let least = exp64(center - rounding);
            low += least;
            low_squares += least * least;
            // No error is larger than all of them together.
            let reach = (radius / t * (1.0 + SLACK)).min(budget);
            let weight = exp64(center + rounding);
            let bend = if reach <= 1.0 {
                weight * (0.5 + CHORD * reach)
            } else {
                (exp64(center + rounding + reach) * (1.0 + SLACK) - weight * (1.0 + reach)) / (reach * reach)
            };
            Row { weight, reach, bend }
        })
        .collect();

    // At this price no row is worth its whole reach, and the budget is enough for what they spend.
    let norm = rows.iter().map(|r| r.weight * r.weight).sum::<f64>().sqrt();
    let dearest = rows.iter().fold(0.0, |most: f64, r| most.max(r.bend)) + if budget > 0.0 { norm / (2.0 * budget) } else { 0.0 };
    let (mut high, _) = at_price(&rows, dearest, budget);
    let (mut cheap, mut dear) = (dearest / (1u64 << 20) as f64, dearest);
    for _ in 0..STEPS {
        let price = (cheap * dear).sqrt();
        let (bound, spent) = at_price(&rows, price, budget);
        high = high.min(bound);
        if spent > budget * budget {
            cheap = price;
        } else {
            dear = price;
        }
    }
    let low = if low > 0.0 { low * exp64(-budget * low_squares.sqrt() / low * (1.0 + SLACK)) } else { 0.0 };
    // The slack covers the rounding of sums over at most 2²⁰ rows, less than 2⁻³¹ of them.
    high.is_finite().then_some(((low * (1.0 - SLACK) - UNDERFLOW).max(0.0), high * (1.0 + SLACK) + UNDERFLOW))
}

/// The bound from above for one price, and `Σ t_i²` of the errors it is attained at.
fn at_price(rows: &[Row], price: f64, budget: f64) -> (f64, f64) {
    rows.iter().fold((price * budget * budget, 0.0), |(bound, spent), row| {
        let gain = row.bend - price;
        if gain * row.reach >= -0.5 * row.weight {
            // Worth more the further it goes, up to the end of its reach.
            (bound + row.weight * (1.0 + row.reach) + gain * row.reach * row.reach, spent + row.reach * row.reach)
        } else {
            let t = row.weight / (-2.0 * gain);
            (bound + row.weight * (1.0 + 0.5 * t), spent + t * t)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::sampler::weight;
    use sparkplug_exl3::synth::{normal_at, uniform_at};

    /// The sum the sampler would compute for the rows if their exact sums were `score + error`.
    fn weighed(rows: &[(f64, f64)], errors: &[f64], best: f32, temperature: f32) -> f64 {
        rows.iter().zip(errors).map(|(r, x)| weight((r.0 + x) as f32, temperature, best / temperature)).sum()
    }

    /// The bound of the radii alone, as the certificate computes it.
    fn alone(rows: &[(f64, f64)], best: f32, temperature: f32) -> (f64, f64) {
        let ends = |sign: f64| rows.iter().map(|r| weight((r.0 + sign * r.1) as f32, temperature, best / temperature)).sum::<f64>();
        (ends(-1.0), ends(1.0))
    }

    /// Errors within the radii and the joint radius, made to move the sum as far as they can: upwards
    /// the whole radius for the rows that gain most by it. What is left of the budget goes to the
    /// next row (`last`) or along the weights of all the others.
    fn adversary(rows: &[(f64, f64)], joint: f64, best: f32, temperature: f32, sign: f64, last: bool) -> Vec<f64> {
        let (best, t) = (best as f64, temperature as f64);
        let gain = |r: &(f64, f64)| ((r.0 - best) / t).exp() * ((sign * r.1 / t).exp() - 1.0).abs() / (r.1 * r.1).max(1e-300);
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| gain(&rows[b]).total_cmp(&gain(&rows[a])));
        let (mut errors, mut left) = (vec![0.0; rows.len()], joint * joint);
        for &i in order.iter().filter(|_| sign > 0.0) {
            if rows[i].1.powi(2) > left {
                if last {
                    errors[i] = left.sqrt();
                    return errors;
                }
                break;
            }
            errors[i] = rows[i].1;
            left -= errors[i] * errors[i];
        }
        // Relative to the highest score, so that no square underflows.
        let highest = rows.iter().map(|r| r.0).fold(f64::NEG_INFINITY, f64::max);
        let along: Vec<f64> = rows.iter().zip(&errors).map(|(r, &x)| if x == 0.0 { ((r.0 - highest) / t).exp() } else { 0.0 }).collect();
        let norm = along.iter().map(|w| w * w).sum::<f64>().sqrt();
        if norm > 0.0 {
            for ((x, w), r) in errors.iter_mut().zip(&along).zip(rows) {
                *x += (sign * w / norm * left.sqrt()).clamp(-r.1, r.1);
            }
        }
        errors
    }

    /// `n` rows left out below a best logit of 18: normal scores of standard deviation 2, cut off at `cut`.
    fn field(seed: u64, n: usize, cut: f64, radius: impl Fn(usize) -> f64) -> Vec<(f64, f64)> {
        (0..n).map(|i| ((2.0 * normal_at(seed, 0, i as u64) as f64).min(cut), radius(i))).collect()
    }

    #[test]
    fn no_errors_within_both_bounds_leave_the_interval() {
        let mut tightest = f64::INFINITY;
        for case in 0..240u64 {
            let pick = |k: u64, options: &[f64]| options[(uniform_at(case, 9, k) * options.len() as f32) as usize % options.len()];
            let n = pick(0, &[1.0, 2.0, 7.0, 60.0, 900.0]) as usize;
            let radius = pick(1, &[0.0, 0.01, 0.5, 1.0, 3.6, 9.0]);
            let uneven = pick(2, &[0.0, 0.9]);
            let rows = field(case, n, pick(3, &[2.0, 6.0]), |i| radius * (1.0 - uneven * uniform_at(case, 1, i as u64) as f64));
            let all = rows.iter().map(|r| r.1 * r.1).sum::<f64>().sqrt();
            let joint = all * pick(4, &[0.0, 0.03, 0.2, 0.7, 1.0, 5.0]);
            let temperature = pick(5, &[0.05, 0.3, 0.7, 1.0, 1.0, 2.5]) as f32;
            let best = 18.0f32;
            let (low, high) = joint_weight(rows.iter().copied(), joint, best, temperature).unwrap();
            assert!(0.0 <= low && low <= high, "case {case}: [{low}, {high}]");
            let check = |errors: &[f64], what: &str| {
                assert!(errors.iter().zip(&rows).all(|(x, r)| x.abs() <= r.1) && errors.iter().map(|x| x * x).sum::<f64>().sqrt() <= joint * (1.0 + 1e-12));
                let sum = weighed(&rows, errors, best, temperature);
                assert!(low <= sum && sum <= high, "case {case}, {what}: {sum} outside [{low}, {high}]");
                sum
            };
            check(&vec![0.0; n], "no error");
            let upwards = |last| check(&adversary(&rows, joint, best, temperature, 1.0, last), "upwards");
            let most = upwards(true).max(upwards(false));
            check(&adversary(&rows, joint, best, temperature, -1.0, false), "downwards");
            for draw in 0..6u32 {
                // A random direction, as long as the two bounds allow.
                let direction: Vec<f64> = (0..n).map(|i| normal_at(case, 20 + draw, i as u64) as f64).collect();
                let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
                let errors: Vec<f64> = direction.iter().zip(&rows).map(|(x, r)| (x / norm * joint).clamp(-r.1, r.1)).collect();
                check(&errors, "a random direction");
            }
            if n == 900 && most > 1e-60 {
                tightest = tightest.min(most / high);
            }
        }
        // With many rows little is lost against errors that can really happen.
        assert!(tightest > 0.94, "the worst case reaches {tightest} of the bound");
    }

    #[test]
    fn a_joint_radius_leaves_a_fraction_of_what_the_radii_allow() {
        // The peaked regime at 6 bits: a radius of 3.6 logits, a budget for the whole radius of 57 of 40,000 rows.
        let rows = field(5, 40_000, 5.8, |_| 3.6);
        let joint = 3.6 * 57f64.sqrt();
        let (low, high) = joint_weight(rows.iter().copied(), joint, 18.0, 1.0).unwrap();
        let radii = alone(&rows, 18.0, 1.0);
        let center = weighed(&rows, &vec![0.0; rows.len()], 18.0, 1.0);
        assert!(radii.0 < low && low < center && center < high && high < radii.1);
        assert!((high - low) < (radii.1 - radii.0) / 8.0, "[{low}, {high}] against [{}, {}] with a center of {center}", radii.0, radii.1);
        // Smaller budgets give narrower intervals, down to the center; larger ones end at the radii alone.
        let mut last = (center * (1.0 - 1e-4), center * (1.0 + 1e-4));
        for share in [0.0, 0.1, 0.5, 1.0, 3.0] {
            let (low, high) = joint_weight(rows.iter().copied(), share * joint, 18.0, 1.0).unwrap();
            if share == 0.0 {
                assert!(low > last.0 && high < last.1, "[{low}, {high}] around {center}");
            } else {
                assert!(low <= last.0 && high >= last.1, "a budget of {share}: [{low}, {high}] inside {last:?}");
            }
            last = (low, high);
        }
        let everything = rows.iter().map(|r| r.1 * r.1).sum::<f64>().sqrt();
        let (_, high) = joint_weight(rows.iter().copied(), 2.0 * everything, 18.0, 1.0).unwrap();
        assert!((high / radii.1 - 1.0).abs() < 0.02, "{high} with a budget for every row, {} from the radii", radii.1);
    }

    #[test]
    fn budgets_and_temperatures_that_bound_nothing_say_so() {
        let rows = [(3.0, 0.5), (-2.0, 1.5)];
        let bounds = |joint: f64, best: f32, temperature: f32| joint_weight(rows.iter().copied(), joint, best, temperature);
        for joint in [f64::INFINITY, f64::NAN, -1.0, 1e11] {
            assert_eq!(bounds(joint, 5.0, 1.0), None, "a joint radius of {joint}");
        }
        for temperature in [0.0, 1e-31, f32::MIN_POSITIVE, 1e31, f32::INFINITY, f32::NAN, -1.0] {
            assert_eq!(bounds(1.0, 5.0, temperature), None, "a temperature of {temperature}");
        }
        assert_eq!((bounds(1.0, f32::NAN, 1.0), bounds(1.0, f32::NEG_INFINITY, 1.0)), (None, None));
        // Weights beyond the range of a double: a row far above the best logit, at a low temperature.
        assert_eq!(bounds(1.0, -5.0, 1e-3), None);
        // One row without a bound, among others that have one, leaves the sum without.
        for joint in [0.0, 0.3, 2.0] {
            for row in [(f64::NAN, 0.5), (3.0, f64::NAN), (3.0, f64::INFINITY), (3.0, -1.0), (3.0, -1e-9), (f64::INFINITY, 0.5), (f64::NEG_INFINITY, 0.5)] {
                assert_eq!(joint_weight([rows[0], row, rows[1]].into_iter(), joint, 5.0, 1.0), None, "a row of {row:?}, a joint radius of {joint}");
            }
        }
        // The smallest joint radii there are: no bound, or one that holds.
        let sum = weighed(&rows, &[0.0, 0.0], 5.0, 1.0);
        for joint in [0.0, f64::from_bits(1), f64::MIN_POSITIVE, 1e-200, 1e-160, 1e-30] {
            assert!(bounds(joint, 5.0, 1.0).is_none_or(|(low, high)| low <= sum && sum <= high && high < sum * 1.001), "a joint radius of {joint}");
        }
        // No rows, or rows that weigh nothing.
        assert_eq!(joint_weight(std::iter::empty(), 1.0, 5.0, 1.0), Some((0.0, UNDERFLOW)));
        assert_eq!(joint_weight([(-1e6, 0.5)].into_iter(), 1.0, 5.0, 1.0), Some((0.0, UNDERFLOW)));
        // At the ends of the range of temperatures the interval still holds the sum.
        for (temperature, best) in [(1e30, 5.0f32), (1e30, f32::MAX), (1e-30, 4.0), (1e-3, 4.0)] {
            let (low, high) = bounds(1.0, best, temperature).unwrap();
            for errors in [[0.0, 0.0], [0.5, 0.8], [-0.5, -0.8], [0.0, 1.0]] {
                let sum = weighed(&rows, &errors, best, temperature);
                assert!(low <= sum && sum <= high, "T = {temperature}, best {best}: {sum} outside [{low}, {high}]");
            }
        }
    }

    #[test]
    fn the_tangent_is_above_the_exponential_for_every_reach() {
        // One row at weight 1 (score = best) and the price that makes the budget worth nothing: `1 + t + bend·t²`.
        for reach in [1e-9, 1e-3, 0.3, 0.999, 1.0, 1.001, 2.0, 7.5, 30.0, 300.0] {
            let bend = if reach <= 1.0 { 0.5 + CHORD * reach } else { (exp64(reach) * (1.0 + SLACK) - (1.0 + reach)) / (reach * reach) };
            for step in 0..=400 {
                let t = reach * (step as f64 / 200.0 - 1.0);
                let line = 1.0 + t + bend * t * t;
                assert!(line >= exp64(t) * (1.0 - 1e-15), "reach {reach}, t {t}: {line} below {}", exp64(t));
            }
            let end = 1.0 + reach + bend * reach * reach;
            assert!(end <= exp64(reach) * 1.01, "reach {reach}: {end} at its end, {} is enough", exp64(reach));
        }
    }
}

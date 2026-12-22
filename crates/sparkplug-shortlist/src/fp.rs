//! The arithmetic every bound of this crate is stated in (docs/V2_SHORTLIST_QUANT.md §2.3).
//!
//! A logit is `(S as f32)`, where `S` is [`dot`] of a vocabulary row with the final hidden vector:
//! products of two `f32` values are exact in `f64`, so `S` differs from the real dot product only
//! by the rounding of at most `n − 1` additions, less than `n · 2⁻⁵³` of `‖w‖·‖h‖`. A screen
//! computes its score with the same kernel. Every bound adds [`SLACK`] `= 2⁻³⁰` of the norm
//! products involved, which covers both sums with a margin of four as long as a vector is no
//! longer than [`MAX_LEN`]. Norms are rounded up by the same factor, and anything stored as `f32`
//! is rounded towards the safe side.
//!
//! Casting a bound to `f32` keeps it a bound of the logit: rounding to nearest is monotone, so
//! `S ≤ B` gives `(S as f32) ≤ (B as f32)`.

/// Relative slack of every bound and guard of every comparison: `2⁻³⁰`.
pub const SLACK: f64 = 1.0 / (1u64 << 30) as f64;
/// Longest vector and largest vocabulary the slack covers: `MAX_LEN · 2⁻⁵³ = 2⁻³³`.
pub const MAX_LEN: usize = 1 << 20;

/// `Σ a[k] · x[k]` in `f64`: eight running sums over the index modulo 8, added pairwise, then the
/// remainder. The order is fixed, so the same inputs give the same bits in every caller.
pub fn dot<T: Copy + Into<f64>>(a: &[T], x: &[f64]) -> f64 {
    assert_eq!(a.len(), x.len());
    let mut acc = [0f64; 8];
    let (ca, cx) = (a.chunks_exact(8), x.chunks_exact(8));
    let tail: f64 = ca.remainder().iter().zip(cx.remainder()).map(|(&p, &q)| p.into() * q).sum();
    for (pa, px) in ca.zip(cx) {
        for ((s, &p), &q) in acc.iter_mut().zip(pa).zip(px) {
            *s += p.into() * q;
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail
}

/// The hidden vector as the kernel takes it.
pub fn widen(h: &[f32]) -> Vec<f64> {
    h.iter().map(|&v| v as f64).collect()
}

/// An upper bound of `‖x‖₂`.
pub fn norm_up<T: Copy + Into<f64>>(x: &[T]) -> f64 {
    let sum: f64 = x.iter().map(|&v| v.into() * v.into()).sum();
    sum.sqrt() * (1.0 + SLACK)
}

/// The smallest `f32` that is not below `x`, for a finite `x ≥ 0`; `f32::INFINITY` when there is none.
pub fn up_f32(x: f64) -> f32 {
    debug_assert!(x >= 0.0);
    let y = x as f32;
    if (y as f64) < x {
        f32::from_bits(y.to_bits() + 1)
    } else {
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dot_product_is_exact_where_it_can_be_and_fixed_in_its_order() {
        // Integers below 2²⁴: every product and every partial sum is exact.
        let a: Vec<f32> = (0..37).map(|i| (i * 3 - 40) as f32).collect();
        let x: Vec<f64> = (0..37).map(|i| (17 - i) as f64).collect();
        let want: i64 = (0..37).map(|i| (i * 3 - 40) * (17 - i)).sum();
        assert_eq!(dot(&a, &x), want as f64);
        let codes: Vec<i8> = (0..37).map(|i| (i * 3 - 40) as i8).collect();
        assert_eq!(dot(&codes, &x), want as f64);
        // Not the order of a plain loop: 1e17 + 1 − 1e17 is 0 one way and 1 the other.
        let big = [1e17f64, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e17, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(dot(&[1f32; 16], &big), 1.0, "lane 0 holds 1e17 − 1e17, lane 1 holds 1");
        assert_eq!(dot::<f32>(&[], &[]), 0.0);
    }

    #[test]
    fn norms_and_casts_round_to_the_safe_side() {
        let x = [3.0f32, 4.0];
        assert!(norm_up(&x) >= 5.0 && norm_up(&x) < 5.0 + 1e-8);
        assert_eq!(norm_up::<f64>(&[]), 0.0);
        for value in [0.0, 1.0, 0.1, 1.0 + 1e-12, 16_777_217.0, 3.4e38, 1e-46] {
            let up = up_f32(value);
            assert!(up as f64 >= value, "{up} is below {value}");
            if up > 0.0 {
                let below = f32::from_bits(up.to_bits() - 1);
                assert!((below as f64) < value, "{below} would have done for {value}");
            }
        }
        assert_eq!(up_f32(1.0), 1.0);
        assert_eq!(up_f32(1e39), f32::INFINITY);
        // 2⁻³⁰ covers the rounding of a sum over the longest vector with a margin of four.
        assert!(MAX_LEN as f64 * f64::EPSILON / 2.0 <= SLACK / 4.0);
    }
}

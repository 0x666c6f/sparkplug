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
//!
//! A relative slack says nothing about what underflows. Products and squares of singles cannot, but
//! a basis or a matrix of doubles can hold values whose squares are 0 or infinite. [`norm_up`] and
//! [`crate::spectral`] take those, and nothing else, at another scale: a power of two, so that no digit changes.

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

/// Sums of squares from here to the largest double have lost nothing that counts to underflow: at most
/// `2⁻¹⁰⁷⁵` for each of 2²⁰ terms. Any vector of singles that is not zero is far above it.
const SQUARES: f64 = 1e-300;

/// `‖x · scale‖₂` within less than a quarter of [`SLACK`], and `scale`: 1 unless the squares of `x`
/// leave the range of a double. 0 for zeros alone, infinite with a value that is not finite.
fn scaled_norm<T: Copy + Into<f64>>(x: &[T]) -> (f64, f64) {
    let squares = |scale: f64| x.iter().map(|&v| (v.into() * scale) * (v.into() * scale)).sum::<f64>();
    let plain = squares(1.0);
    if (SQUARES..f64::INFINITY).contains(&plain) {
        return (plain.sqrt(), 1.0);
    }
    let most = x.iter().map(|&v| v.into().abs()).fold(0.0, larger);
    if most == 0.0 || !most.is_finite() {
        return (if most == 0.0 { 0.0 } else { f64::INFINITY }, 1.0);
    }
    let scale = unit_scale(most);
    (squares(scale).sqrt(), scale)
}

/// `‖x‖₂`, rounded to nearest: for a vector to be divided by it. A bound takes [`norm_up`].
pub(crate) fn norm<T: Copy + Into<f64>>(x: &[T]) -> f64 {
    let (norm, scale) = scaled_norm(x);
    norm / scale
}

/// An upper bound of `‖x‖₂`, for values of any size: 0 for zeros alone, and infinite where a value is
/// not finite or the norm is beyond a double.
pub fn norm_up<T: Copy + Into<f64>>(x: &[T]) -> f64 {
    let (norm, scale) = scaled_norm(x);
    unscale_up(norm * (1.0 + SLACK), scale)
}

/// The larger of two magnitudes; one that is not a number is larger than any.
pub(crate) fn larger(a: f64, b: f64) -> f64 {
    if b > a || b.is_nan() {
        b
    } else {
        a
    }
}

/// The power of two that brings `most`, positive and finite, to between 1 and 4; one below the normal
/// range, which would take a larger power than there is, to 2⁻⁵² at least. Multiplying by it is exact
/// but for values 2¹⁰²² times smaller than `most`.
pub(crate) fn unit_scale(most: f64) -> f64 {
    let exponent = (most.to_bits() >> 52).clamp(1, 2045);
    f64::from_bits((2046 - exponent) << 52)
}

/// The smallest double that is not below `x / scale`, for `x ≥ 0` and a `scale` of [`unit_scale`].
pub(crate) fn unscale_up(x: f64, scale: f64) -> f64 {
    let y = x / scale;
    // The quotient is `x / scale` itself unless it is below the normal range, and the product always exact.
    if y * scale < x {
        f64::from_bits(y.to_bits() + 1)
    } else {
        y
    }
}

/// `radius · gauge`, a bound of `‖E x‖` where `‖E‖ ≤ radius` and `‖x‖ ≤ gauge`. A gauge of 0 is that of a
/// vector of zeros, and leaves nothing of any radius: of an infinite one, too, where a plain product is
/// not a number.
pub(crate) fn reach(radius: f64, gauge: f64) -> f64 {
    if gauge == 0.0 {
        0.0
    } else {
        radius * gauge
    }
}

/// The smallest `f32` that is not below `x`; `f32::INFINITY` when there is none, and for an `x` that is
/// not a number, which is no bound of anything.
pub fn up_f32(x: f64) -> f32 {
    let y = x as f32;
    if x.is_nan() {
        f32::INFINITY
    } else if (y as f64) < x {
        // The next one up: away from zero for a positive number, towards it for a negative one.
        f32::from_bits(if y >= 0.0 { y.to_bits() + 1 } else { y.to_bits() - 1 })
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

    #[test]
    fn a_cast_goes_up_to_the_next_single_and_no_further() {
        // Around singles of every exponent and either sign: the number itself, a hair above it, a hair
        // below it, and the midpoint to the next one, which rounding to nearest sends to the even side.
        let odd_and_even = [0u32, 1, 2, 0x2A_AAAB, 0x7F_FFFE, 0x7F_FFFF];
        for bits in (0u32..255).flat_map(|e| odd_and_even.map(|m| e << 23 | m)) {
            let (x, next) = (f32::from_bits(bits), f32::from_bits(bits + 1));
            assert_eq!((up_f32(x as f64), up_f32(-x as f64)), (x, -x));
            if next.is_finite() {
                let (low, high) = (x as f64, next as f64);
                for part in [1e-6, 0.5, 1.0 - 1e-6] {
                    let between = low + part * (high - low);
                    assert!(low < between && between < high);
                    assert_eq!((up_f32(between), up_f32(-between)), (next, -x), "{part} of the way from {x:e} to {next:e}");
                }
            }
        }
        // The largest single is finite, everything above it is not; what is not a number bounds nothing.
        assert_eq!((up_f32(f32::MAX as f64), up_f32(f32::MAX as f64 * (1.0 + 1e-15))), (f32::MAX, f32::INFINITY));
        assert_eq!((up_f32(f64::INFINITY), up_f32(f64::NEG_INFINITY), up_f32(f64::NAN)), (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY));
        assert_eq!(up_f32(-1e300), f32::MIN, "the smallest single that is not below it is finite");
    }

    #[test]
    fn a_norm_is_an_upper_bound_at_every_scale() {
        // 3-4-5 triangles whose squares are 0, inexact, ordinary and infinite. The largest value decides the
        // scale, so the small one of a pair may vanish beside it.
        for exponent in (-1074..=1020).step_by(3) {
            let unit = if exponent < -1022 { f64::from_bits(1 << (exponent + 1074)) } else { f64::from_bits(((exponent + 1023) as u64) << 52) };
            let (exact, bound) = (5.0 * unit, norm_up(&[3.0 * unit, -4.0 * unit]));
            assert!(bound >= exact, "2^{exponent}: {bound:e} is below {exact:e}");
            assert!(bound <= exact * (1.0 + 2.0 * SLACK) + f64::from_bits(1), "2^{exponent}: {bound:e} for {exact:e}");
            assert!((norm(&[3.0 * unit, -4.0 * unit]) / exact - 1.0).abs() < 1e-9 || exponent < -1040);
            // Of one value the norm is that value.
            assert!(norm_up(&[unit]) >= unit && norm_up(&[unit, 0.0, unit * 1e-30]) >= unit);
        }
        // √2, √3 and √5 of the smallest double lie between two doubles: a bound is the upper one. With its slack, 1 does, too.
        let least = f64::from_bits(1);
        assert_eq!([1, 2, 3, 5].map(|n| norm_up(&vec![least; n]).to_bits()), [2, 2, 2, 3]);
        // A norm beyond a double is infinite, and so is one of values that are not finite, wherever they stand.
        assert_eq!((norm_up(&[f64::MAX, f64::MAX]), norm_up(&[f64::MAX])), (f64::INFINITY, f64::INFINITY));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..3 {
                let mut x = [1.0, 1e200, 1e-200];
                x[at] = bad;
                assert_eq!(norm_up(&x), f64::INFINITY, "{x:?}");
            }
        }
        assert_eq!((norm_up(&[0.0f64, -0.0]), norm::<f64>(&[])), (0.0, 0.0));
        // Singles never need another scale: the smallest and the largest have squares a double holds.
        for x in [f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX] {
            assert_eq!(scaled_norm(&[x, x]).1, 1.0);
            assert!(norm_up(&[x, x]) >= x as f64 * std::f64::consts::SQRT_2);
        }
    }

    #[test]
    fn a_scale_is_exact_there_and_never_down_on_the_way_back() {
        for most in [f64::from_bits(1), f64::from_bits(12_345), f64::MIN_POSITIVE, 1e-200, 0.3, 1.0, 1.999, 1e200, f64::MAX / 2.0, f64::MAX] {
            let scale = unit_scale(most);
            let scaled = most * scale;
            assert!(scale.is_normal() && scale.to_bits() << 12 == 0, "{scale:e} is a power of two");
            assert!((1.0..4.0).contains(&scaled) || (most < f64::MIN_POSITIVE && scaled >= f64::EPSILON), "{most:e} becomes {scaled}");
            assert_eq!(scaled / scale, most);
            for x in [scaled, scaled * 1.1, scaled * (1.0 + 1e-15), scaled / 3.0] {
                let back = unscale_up(x, scale);
                assert!(back * scale >= x, "{back:e} is below {x} at {scale:e}");
            }
        }
        // A gauge of 0 is a vector of zeros; any other one takes an infinite radius with it.
        assert_eq!((reach(f64::INFINITY, 0.0), reach(3.0, 0.5), reach(f64::INFINITY, 1e-300)), (0.0, 1.5, f64::INFINITY));
    }
}

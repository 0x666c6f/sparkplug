//! Decimal numbers, exactly: the bounds and constants of a schema. They are compared with the
//! digits of a literal and never pass through `f64`, so `0.1` is a tenth and an integer of
//! thirty digits is itself.
use crate::json::text_size;
use std::cmp::Ordering;
use std::fmt;

/// The largest power of ten a schema's number may have, either way.
pub(crate) const MAX_MAG: i64 = 10_000;

/// `±0.d₁d₂…dₙ × 10^mag`, with `d₁` and `dₙ` not zero. Zero has no digits, `mag` 0 and no sign.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Decimal {
    negative: bool,
    digits: Vec<u8>,
    mag: i64,
}

impl Decimal {
    pub fn zero() -> Decimal {
        Decimal { negative: false, digits: vec![], mag: 0 }
    }

    /// From the ASCII digits before and after the point and the exponent. `None` if the number is
    /// too large or too small for a schema ([`MAX_MAG`]).
    pub(crate) fn from_parts(negative: bool, int: &[u8], frac: &[u8], exp: i64) -> Option<Decimal> {
        let all: Vec<u8> = int.iter().chain(frac).map(|c| c - b'0').collect();
        let (Some(first), Some(last)) = (all.iter().position(|d| *d != 0), all.iter().rposition(|d| *d != 0)) else {
            return Some(Decimal::zero());
        };
        let mag = (int.len() as i64 - first as i64).saturating_add(exp);
        ((-MAX_MAG..=MAX_MAG).contains(&mag) && last - first <= MAX_MAG as usize).then(|| Decimal { negative, digits: all[first..=last].to_vec(), mag })
    }

    pub fn is_zero(&self) -> bool {
        self.digits.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// No fractional part: `1.0` and `1e3` are integers, as Draft 7 counts them.
    pub fn is_integer(&self) -> bool {
        self.mag >= self.digits.len() as i64
    }

    /// The significant digits, 0 to 9, without leading or trailing zeros.
    pub(crate) fn digits(&self) -> &[u8] {
        &self.digits
    }

    pub(crate) fn mag(&self) -> i64 {
        self.mag
    }

    pub(crate) fn negated(&self) -> Decimal {
        Decimal { negative: !self.negative && !self.is_zero(), ..self.clone() }
    }

    /// The value as a count (`minLength`, `maxItems`): a non-negative integer, at most `u32::MAX`
    /// (a larger one bounds nothing that fits in memory).
    pub(crate) fn as_count(&self) -> Option<u32> {
        if self.negative || !self.is_integer() {
            return None;
        }
        let n = self.integer_digits().iter().fold(0u64, |n, d| (n * 10 + *d as u64).min(u32::MAX as u64));
        Some(n as u32)
    }

    /// The least integer that is at least the number, or above it if `strictly`.
    pub(crate) fn integer_above(&self, strictly: bool) -> Decimal {
        match (self.is_integer(), self.negative) {
            (true, _) if !strictly => self.clone(),
            (true, true) => self.toward_zero(),
            (false, true) => self.truncated(),
            (_, false) => self.truncated().away_from_zero(),
        }
    }

    /// The greatest integer that is at most the number, or below it if `strictly`.
    pub(crate) fn integer_below(&self, strictly: bool) -> Decimal {
        self.negated().integer_above(strictly).negated()
    }

    /// The digits of the integer part, most significant first.
    fn integer_digits(&self) -> Vec<u8> {
        (0..self.mag.max(0) as usize).map(|i| self.digits.get(i).copied().unwrap_or(0)).collect()
    }

    fn from_integer_digits(negative: bool, digits: &[u8]) -> Decimal {
        let ascii: Vec<u8> = digits.iter().map(|d| d + b'0').collect();
        Decimal::from_parts(negative, &ascii, &[], 0).expect("one away from an integer in range")
    }

    fn truncated(&self) -> Decimal {
        Decimal::from_integer_digits(self.negative, &self.integer_digits())
    }

    /// The integer with a magnitude larger by one, of the same sign (zero counts as positive).
    fn away_from_zero(&self) -> Decimal {
        let mut d = self.integer_digits();
        for i in (0..d.len()).rev() {
            if d[i] < 9 {
                d[i] += 1;
                return Decimal::from_integer_digits(self.negative, &d);
            }
            d[i] = 0;
        }
        d.insert(0, 1);
        // One digit more than the largest number in range is still a number this type can hold.
        Decimal { negative: self.negative, digits: vec![1], mag: d.len() as i64 }
    }

    /// The integer, not zero, with a magnitude smaller by one.
    fn toward_zero(&self) -> Decimal {
        let mut d = self.integer_digits();
        for i in (0..d.len()).rev() {
            if d[i] > 0 {
                d[i] -= 1;
                break;
            }
            d[i] = 9;
        }
        Decimal::from_integer_digits(self.negative, &d)
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Decimal) -> Ordering {
        let sign = |d: &Decimal| if d.is_zero() { 0 } else { 1 - 2 * d.negative as i32 };
        let magnitude = || self.mag.cmp(&other.mag).then_with(|| self.digits.cmp(&other.digits));
        match (sign(self), sign(other)) {
            (a, b) if a != b => a.cmp(&b),
            (0, _) => Ordering::Equal,
            (1, _) => magnitude(),
            _ => magnitude().reverse(),
        }
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Decimal) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits: String = self.digits.iter().map(|d| (d + b'0') as char).collect();
        let sign = if self.negative { "-" } else { "" };
        let n = self.digits.len() as i64;
        match self.mag {
            _ if self.is_zero() => f.write_str("0"),
            m if !(-5..=21).contains(&m) => write!(f, "{sign}{digits}e{}", m - n),
            m if m >= n => write!(f, "{sign}{digits}{}", "0".repeat((m - n) as usize)),
            m if m > 0 => write!(f, "{sign}{}.{}", &digits[..m as usize], &digits[m as usize..]),
            m => write!(f, "{sign}0.{}{digits}", "0".repeat(-m as usize)),
        }
    }
}

/// One end of a range of numbers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Bound {
    pub at: Decimal,
    /// The end itself belongs to the range.
    pub closed: bool,
}

/// The numbers between two ends; a missing end is an infinity.
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub(crate) struct Range {
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
}

impl Range {
    /// Moves the lower end up to `b` if that is the tighter one.
    pub fn at_least(&mut self, b: Bound) {
        let tighter = self.lo.as_ref().is_none_or(|lo| b.at > lo.at || (b.at == lo.at && !b.closed));
        if tighter {
            self.lo = Some(b);
        }
    }

    /// Moves the upper end down to `b` if that is the tighter one.
    pub fn at_most(&mut self, b: Bound) {
        let tighter = self.hi.as_ref().is_none_or(|hi| b.at < hi.at || (b.at == hi.at && !b.closed));
        if tighter {
            self.hi = Some(b);
        }
    }

    /// The same integers between closed ends.
    pub fn to_integers(&self) -> Range {
        let lo = self.lo.as_ref().map(|b| Bound { at: b.at.integer_above(!b.closed), closed: true });
        let hi = self.hi.as_ref().map(|b| Bound { at: b.at.integer_below(!b.closed), closed: true });
        Range { lo, hi }
    }

    /// How much there is to look at. A number may have thousands of digits.
    pub fn size(&self) -> usize {
        [&self.lo, &self.hi].into_iter().flatten().map(|b| text_size(b.at.digits().len())).sum()
    }

    pub fn is_empty(&self) -> bool {
        match (&self.lo, &self.hi) {
            (Some(lo), Some(hi)) => lo.at > hi.at || (lo.at == hi.at && !(lo.closed && hi.closed)),
            _ => false,
        }
    }

    /// Every number of `other` is in the range. The other one is not empty.
    pub fn contains_all(&self, other: &Range) -> bool {
        let mut both = self.clone();
        other.lo.iter().for_each(|b| both.at_least(b.clone()));
        other.hi.iter().for_each(|b| both.at_most(b.clone()));
        both == *other
    }

    pub fn contains(&self, x: &Decimal) -> bool {
        self.lo.as_ref().is_none_or(|b| *x > b.at || (*x == b.at && b.closed)) && self.hi.as_ref().is_none_or(|b| *x < b.at || (*x == b.at && b.closed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value;

    fn d(s: &str) -> Decimal {
        match Value::parse(s) {
            Ok(Value::Number(d)) => d,
            other => panic!("{s}: {other:?}"),
        }
    }

    #[test]
    fn a_number_has_one_representation() {
        for (a, b) in [("1", "1.0"), ("100", "1e2"), ("0.5", "5e-1"), ("-0", "0"), ("0.000", "0e7"), ("-12.50", "-1.25e1"), ("1E+3", "1000")] {
            assert_eq!(d(a), d(b), "{a} = {b}");
        }
        assert_ne!(d("0.1"), d("0.10000000000000000555"));
    }

    #[test]
    fn numbers_are_ordered_by_value() {
        let sorted = ["-1e30", "-10", "-9.99", "-1", "-0.01", "0", "1e-9", "0.1", "0.11", "0.9", "1", "1.5", "9", "10", "10.01", "99", "1e2", "1e30"];
        for (i, a) in sorted.iter().enumerate() {
            for (j, b) in sorted.iter().enumerate() {
                assert_eq!(d(a).cmp(&d(b)), i.cmp(&j), "{a} against {b}");
            }
        }
    }

    #[test]
    fn integers_next_to_a_number() {
        for (x, above, strictly_above, below, strictly_below) in [
            ("2.5", "3", "3", "2", "2"),
            ("-2.5", "-2", "-2", "-3", "-3"),
            ("0.001", "1", "1", "0", "0"),
            ("-0.001", "0", "0", "-1", "-1"),
            ("7", "7", "8", "7", "6"),
            ("-7", "-7", "-6", "-7", "-8"),
            ("0", "0", "1", "0", "-1"),
            ("999", "999", "1000", "999", "998"),
            ("-1000", "-1000", "-999", "-1000", "-1001"),
            ("1", "1", "2", "1", "0"),
            ("99.5", "100", "100", "99", "99"),
        ] {
            assert_eq!(d(x).integer_above(false), d(above), "⌈{x}⌉");
            assert_eq!(d(x).integer_above(true), d(strictly_above), "above {x}");
            assert_eq!(d(x).integer_below(false), d(below), "⌊{x}⌋");
            assert_eq!(d(x).integer_below(true), d(strictly_below), "below {x}");
        }
        assert!(d("1e3").is_integer() && d("100e-2").is_integer() && !d("15e-1").is_integer() && d("0.0").is_integer());
    }

    #[test]
    fn counts_and_text() {
        assert_eq!((d("12").as_count(), d("3.0").as_count(), d("-1").as_count(), d("1.5").as_count()), (Some(12), Some(3), None, None));
        assert_eq!((d("0").as_count(), d("1e40").as_count()), (Some(0), Some(u32::MAX)));
        for s in ["0", "-12.5", "1200", "0.001", "1e30", "-7e-9", "123456789012345678901"] {
            assert_eq!(d(s).to_string(), s);
        }
    }

    #[test]
    fn ranges_tighten_and_may_be_empty() {
        let b = |s: &str, closed| Bound { at: d(s), closed };
        let mut r = Range::default();
        assert!(!r.is_empty() && r.contains(&d("-1e9")));
        r.at_least(b("1", true));
        r.at_least(b("0", true));
        r.at_least(b("1", false));
        r.at_least(b("1", true));
        r.at_most(b("3", true));
        r.at_most(b("4", false));
        assert_eq!(r, Range { lo: Some(b("1", false)), hi: Some(b("3", true)) });
        assert!(!r.contains(&d("1")) && r.contains(&d("1.0001")) && r.contains(&d("3")) && !r.contains(&d("3.1")));
        assert_eq!(r.to_integers(), Range { lo: Some(b("2", true)), hi: Some(b("3", true)) });
        r.at_most(b("1", true));
        assert!(r.is_empty());
        assert!(Range { lo: Some(b("1.2", true)), hi: Some(b("1.8", true)) }.to_integers().is_empty());
        let (small, large) = (Range { lo: Some(b("1", false)), hi: Some(b("2", true)) }, Range { lo: Some(b("1", true)), hi: None });
        assert!(large.contains_all(&small) && !small.contains_all(&large) && large.contains_all(&large));
        let long = Range { lo: None, hi: Some(b(&format!("0.{}", "7".repeat(1000)), true)) };
        assert_eq!([Range::default(), large, small, long].map(|r| r.size()), [0, 1, 2, 4]);
    }
}

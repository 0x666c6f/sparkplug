//! Numbers, digit by digit: whether the digits so far can still become a number within bounds.
//!
//! A literal is `±0.d₁d₂…dₙ × 10^mag`, where `d₁` is its first digit that is not zero. Which
//! numbers it can become depends on `mag` and on how its digits compare with those of the bounds.
//! The digits of all bounds of a grammar are one sorted table, and the digits so far are a prefix
//! of a slice of it: the bounds before the slice are smaller, those after it larger. So a literal
//! of any length has a state of fixed size, and comparisons are exact.
use crate::decimal::{Bound, Decimal, Range};
use crate::NONE;
use std::cmp::Ordering;

/// Beyond every exponent of ten that matters.
const FAR: i64 = 1 << 40;

/// The digits of the bounds of a grammar, sorted, each once.
#[derive(Debug, Clone, Default)]
pub(crate) struct Digits {
    flat: Vec<u8>,
    start: Vec<u32>,
}

impl Digits {
    pub fn heap_bytes(&self) -> usize {
        crate::grammar::reserved(&self.flat) + crate::grammar::reserved(&self.start)
    }

    pub fn new(numbers: impl Iterator<Item = Decimal>) -> Digits {
        let mut all: Vec<Vec<u8>> = numbers.filter(|d| !d.is_zero()).map(|d| d.digits().to_vec()).collect();
        all.sort();
        all.dedup();
        let mut table = Digits { flat: vec![], start: vec![0] };
        for digits in all {
            table.flat.extend(digits);
            table.start.push(table.flat.len() as u32);
        }
        table
    }

    fn len(&self) -> u32 {
        self.start.len() as u32 - 1
    }

    fn get(&self, rank: u32) -> &[u8] {
        &self.flat[self.start[rank as usize] as usize..self.start[rank as usize + 1] as usize]
    }

    fn rank(&self, digits: &[u8]) -> u32 {
        let rank = first_not(0..self.len(), |rank| self.get(rank) < digits);
        debug_assert_eq!(self.get(rank), digits);
        rank
    }

    /// The part of the slice whose digit at `depth` is `d`; where it would be, if there is none.
    #[inline]
    fn narrow(&self, slice: (u32, u32), depth: u32, d: u8) -> (u32, u32) {
        let digit = |rank: u32| {
            let at = self.start[rank as usize] + depth;
            if at < self.start[rank as usize + 1] {
                self.flat[at as usize]
            } else {
                0
            }
        };
        // The digits before this one are the same in all of the slice, so these are in order.
        let from = first_not(slice.0..slice.1, |rank| digit(rank) < d);
        (from, first_not(from..slice.1, |rank| digit(rank) == d))
    }
}

/// The first rank that does not pass, where those that pass come before all others.
#[inline]
fn first_not(ranks: std::ops::Range<u32>, passes: impl Fn(u32) -> bool) -> u32 {
    let (mut from, mut to) = (ranks.start, ranks.end);
    while from < to {
        let middle = from + (to - from) / 2;
        if passes(middle) {
            from = middle + 1;
        } else {
            to = middle;
        }
    }
    from
}

/// How far into the literal: which bytes may follow, and whether it may end here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Phase {
    Sign,
    /// The integer part is `0`.
    Zero,
    Integer,
    Point,
    Fraction,
    /// After `e`.
    Mark,
    ExponentSign,
    Exponent,
}

/// A place inside a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Num {
    phase: Phase,
    negative: bool,
    /// The exponent is.
    down: bool,
    /// The bounds that the digits are a prefix of.
    slice: (u32, u32),
    /// Digits from the first that is not zero, and up to the last that is not.
    digits: u32,
    significant: u32,
    /// The power of ten, without the exponent. While all digits are zero, minus the number of
    /// them after the point: what it will be if the next one is not.
    mag: i32,
    exponent: u32,
    /// The parts of a literal, as [`WHOLE`] and [`FRACTION`], in which no digit can put it out of
    /// reach.
    free: u8,
}

const WHOLE: u8 = 1;
const FRACTION: u8 = 2;
/// Digits, and powers of ten either way, that a literal has at most while it is free: far from
/// where the doubles end.
const FREE: u32 = 250;

/// An end of a range of magnitudes: `0.digits × 10^mag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct End {
    mag: i64,
    /// In the table of digits.
    rank: u32,
    len: u32,
    closed: bool,
    /// The digits are a single 1, so nothing below the end has its `mag`.
    least: bool,
}

/// The numbers of one sign in a range, by magnitude. Without a lower end they go down to zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Side {
    lo: Option<End>,
    hi: End,
}

/// A range of numbers, or of integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Interval {
    integer: bool,
    zero: bool,
    above: Option<Side>,
    below: Option<Side>,
}

/// One number that a schema spells out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Point {
    negative: bool,
    mag: i64,
    /// [`NONE`] for zero.
    rank: u32,
    len: u32,
}

/// The largest finite double. A larger number is JSON, but readers refuse it or call it infinite.
pub(crate) fn largest() -> Decimal {
    Decimal::from_parts(false, b"17976931348623157", b"", 292).expect("in range")
}

/// Cuts a range to the finite doubles.
pub(crate) fn finite(mut range: Range) -> Range {
    range.at_most(Bound { at: largest(), closed: true });
    range.at_least(Bound { at: largest().negated(), closed: true });
    range
}

impl Interval {
    /// `range` has both ends ([`finite`]) and is not empty; `integer` ones are closed and integers.
    pub fn new(range: &Range, integer: bool, table: &Digits) -> Interval {
        let (lo, hi) = (range.lo.as_ref().expect("a lower end"), range.hi.as_ref().expect("an upper end"));
        let end = |b: &Bound| End {
            mag: b.at.mag(),
            rank: table.rank(b.at.digits()),
            len: b.at.digits().len() as u32,
            closed: b.closed,
            least: b.at.digits() == [1],
        };
        // The side that reaches from `near`, or from zero, to `far`.
        let side = |near: &Bound, far: &Bound, negative: bool| {
            let beyond_zero = |b: &Bound| !b.at.is_zero() && b.at.is_negative() == negative;
            beyond_zero(far).then(|| Side { lo: beyond_zero(near).then(|| end(near)), hi: end(far) })
        };
        Interval { integer, zero: range.contains(&Decimal::zero()), above: side(lo, hi, false), below: side(hi, lo, true) }
    }

    /// Whether the literal can still become a number of the interval; in [`crate::NumberForm::Plain`]
    /// if `plain`.
    pub fn reachable(&self, n: &Num, plain: bool) -> bool {
        let whole_only = plain && self.integer;
        if whole_only && n.phase > Phase::Integer || plain && n.phase >= Phase::Mark {
            return false;
        }
        if n.digits == 0 {
            if self.zero && !(plain && n.negative) {
                return true;
            }
            if n.phase >= Phase::Mark || whole_only && n.phase == Phase::Zero {
                return false;
            }
        }
        let Some(side) = (if n.negative { &self.below } else { &self.above }) else { return false };
        // The powers of ten at which some continuation of the digits is within the ends.
        let mut from = side.lo.as_ref().map_or(-FAR, |lo| lo.mag + n.too_low(lo) as i64);
        let to = side.hi.mag - n.too_high(&side.hi) as i64;
        if self.integer {
            from = from.max(n.significant as i64).max(1);
        }
        from <= to && n.reaches(from, to, plain)
    }

    /// The parts of a literal of this sign in which more digits always lead to a number of the
    /// interval, because it goes from zero to as good as the largest double.
    pub fn free(&self, negative: bool, plain: bool) -> u8 {
        match if negative { &self.below } else { &self.above } {
            Some(Side { lo: None, hi }) if hi.mag > 300 => WHOLE | if plain && self.integer { 0 } else { FRACTION },
            _ => 0,
        }
    }

    /// Whether the literal, ending here, is a number of the interval.
    pub fn accepts(&self, n: &Num, plain: bool) -> bool {
        if !n.may_end() || plain && (n.phase == Phase::Exponent || self.integer && n.phase == Phase::Fraction) {
            return false;
        }
        if n.digits == 0 {
            return self.zero && !(plain && n.negative);
        }
        let Some(side) = (if n.negative { &self.below } else { &self.above }) else { return false };
        let mag = n.final_mag();
        let versus = |end: &End| mag.cmp(&end.mag).then_with(|| n.compare(end.rank, end.len));
        let inside = |ordering: Ordering, end: &End, wanted: Ordering| ordering == wanted || ordering == Ordering::Equal && end.closed;
        (!self.integer || mag >= n.significant as i64)
            && side.lo.as_ref().is_none_or(|lo| inside(versus(lo), lo, Ordering::Greater))
            && inside(versus(&side.hi), &side.hi, Ordering::Less)
    }
}

impl Point {
    pub fn new(at: &Decimal, table: &Digits) -> Point {
        let rank = if at.is_zero() { NONE } else { table.rank(at.digits()) };
        Point { negative: at.is_negative(), mag: at.mag(), rank, len: at.digits().len() as u32 }
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// The part of a list of points, in the order of their ranks, that the digits of a literal may
    /// become. Zero has the last rank.
    pub fn with_digits<'p>(points: &'p [Point], n: &Num) -> &'p [Point] {
        if n.digits == 0 || points.is_empty() {
            return points;
        }
        let from = points.partition_point(|p| p.rank < n.slice.0);
        let len = points[from..].partition_point(|p| p.rank < n.slice.1);
        &points[from..from + len]
    }

    fn is_integer(&self) -> bool {
        self.mag >= self.len as i64
    }

    pub fn reachable(&self, n: &Num, plain: bool) -> bool {
        if self.rank == NONE {
            return n.digits == 0 && !(plain && (n.negative || n.phase != Phase::Zero));
        }
        if self.negative != n.negative || n.digits > 0 && !(n.slice.0 <= self.rank && self.rank < n.slice.1) {
            return false;
        }
        if !plain {
            let digits = n.phase < Phase::Mark || n.digits > 0 && n.compare(self.rank, self.len) == Ordering::Equal;
            return digits && n.reaches(self.mag, self.mag, false);
        }
        match n.phase {
            Phase::Sign => true,
            Phase::Integer => n.digits as i64 <= self.mag,
            Phase::Zero | Phase::Point | Phase::Fraction if n.digits == 0 => self.mag <= n.mag as i64,
            // All that is left are digits of the fraction, up to the last that is not zero.
            Phase::Point | Phase::Fraction => self.mag == n.mag as i64 && !self.is_integer() && n.digits <= self.len,
            _ => false,
        }
    }

    pub fn accepts(&self, n: &Num, plain: bool) -> bool {
        if !n.may_end() {
            return false;
        }
        if self.rank == NONE {
            return n.digits == 0 && !(plain && (n.negative || n.phase != Phase::Zero));
        }
        let equal = n.digits > 0 && self.negative == n.negative && n.final_mag() == self.mag && n.compare(self.rank, self.len) == Ordering::Equal;
        equal && (!plain || n.phase == Phase::Integer || n.phase == Phase::Fraction && !self.is_integer() && n.digits == self.len)
    }
}

impl Num {
    /// The state after the first byte of a literal.
    pub fn first(b: u8, table: &Digits) -> Option<Num> {
        let slice = (0, table.len());
        let mut n = Num { phase: Phase::Sign, negative: b == b'-', down: false, slice, digits: 0, significant: 0, mag: 0, exponent: 0, free: 0 };
        (n.negative || n.step(b, table)).then_some(n)
    }

    /// Takes one more byte. If JSON does not allow it, it returns false and nothing changes.
    #[inline]
    pub fn step(&mut self, b: u8, table: &Digits) -> bool {
        use Phase::*;
        self.phase = match (self.phase, b) {
            (Sign, b'0') => Zero,
            (Sign | Integer, b'0'..=b'9') => {
                self.push(b - b'0', table);
                self.mag += 1;
                Integer
            }
            (Zero | Integer, b'.') => Point,
            (Point | Fraction, b'0') if self.digits == 0 => {
                self.mag -= 1;
                Fraction
            }
            (Point | Fraction, b'0'..=b'9') => {
                self.push(b - b'0', table);
                Fraction
            }
            (Zero | Integer | Fraction, b'e' | b'E') => Mark,
            (Mark, b'+' | b'-') => {
                self.down = b == b'-';
                ExponentSign
            }
            (Mark | ExponentSign | Exponent, b'0'..=b'9') => {
                self.exponent = self.exponent.saturating_mul(10).saturating_add((b - b'0') as u32);
                Exponent
            }
            _ => return false,
        };
        true
    }

    fn push(&mut self, d: u8, table: &Digits) {
        self.slice = table.narrow(self.slice, self.digits, d);
        self.digits += 1;
        if d != 0 {
            self.significant = self.digits;
        }
    }

    /// Lets the literal go on without a look at the intervals where one of them
    /// [is free](Interval::free).
    pub fn set_free(&mut self, free: impl Fn(bool) -> u8) {
        self.free = free(self.negative);
    }

    /// Whether it is certain, without a look at them, that some interval can be reached.
    #[inline]
    pub fn is_free(&self) -> bool {
        let part = match self.phase {
            Phase::Integer => WHOLE,
            Phase::Point | Phase::Fraction => FRACTION,
            _ => 0,
        };
        self.free & part != 0 && self.digits > 0 && self.digits < FREE && self.mag.unsigned_abs() < FREE
    }

    /// The literal is a number as it stands.
    pub fn may_end(&self) -> bool {
        matches!(self.phase, Phase::Zero | Phase::Integer | Phase::Fraction | Phase::Exponent)
    }

    fn final_mag(&self) -> i64 {
        let e = self.exponent as i64;
        self.mag as i64 + if self.down { -e } else { e }
    }

    /// The digits against those of a bound, both read as fractions.
    fn compare(&self, rank: u32, len: u32) -> Ordering {
        if rank < self.slice.0 {
            return Ordering::Greater;
        }
        if rank < self.slice.1 && len <= self.digits {
            return Ordering::Equal;
        }
        Ordering::Less
    }

    /// At the power of ten of the lower end, no continuation of the digits is within the range.
    fn too_low(&self, lo: &End) -> bool {
        if self.phase < Phase::Mark {
            return self.digits > 0 && lo.rank >= self.slice.1;
        }
        // No digit can follow.
        match self.compare(lo.rank, lo.len) {
            Ordering::Less => true,
            Ordering::Equal => !lo.closed,
            Ordering::Greater => false,
        }
    }

    /// At the power of ten of the upper end, no continuation of the digits is within the range.
    fn too_high(&self, hi: &End) -> bool {
        if self.digits == 0 {
            return hi.least && !hi.closed;
        }
        match self.compare(hi.rank, hi.len) {
            Ordering::Less => false,
            Ordering::Equal => !hi.closed,
            Ordering::Greater => true,
        }
    }

    /// Whether some continuation has a power of ten `from..=to`.
    fn reaches(&self, from: i64, to: i64, plain: bool) -> bool {
        let mag = self.mag as i64;
        match self.phase {
            Phase::Sign => true,
            // More digits before the point, or none.
            Phase::Integer if plain => to >= mag,
            // More zeros after the point.
            Phase::Zero | Phase::Point | Phase::Fraction if plain && self.digits == 0 => from <= mag,
            Phase::Point | Phase::Fraction if plain => from <= mag && mag <= to,
            _ if plain => false,
            Phase::Zero | Phase::Integer | Phase::Point | Phase::Fraction | Phase::Mark => true,
            Phase::ExponentSign | Phase::Exponent => {
                let (least, most) = if self.down { (mag - to, mag - from) } else { (from - mag, to - mag) };
                if most < 0 {
                    return false;
                }
                // `x` and, with j more digits, x·10ʲ to x·10ʲ + 10ʲ - 1.
                let (mut lo, mut hi) = (self.exponent as i64, self.exponent as i64);
                if lo == 0 {
                    return true;
                }
                while lo <= most {
                    if hi >= least {
                        return true;
                    }
                    (lo, hi) = (lo.saturating_mul(10), hi.saturating_mul(10).saturating_add(9));
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value;

    fn after(n: &Num, b: u8, table: &Digits) -> Option<Num> {
        let mut next = *n;
        next.step(b, table).then_some(next)
    }

    fn d(s: &str) -> Decimal {
        match Value::parse(s) {
            Ok(Value::Number(d)) => d,
            other => panic!("{s}: {other:?}"),
        }
    }

    /// `[1,5)` as a range; an empty end is an infinity.
    fn range(text: &str) -> Range {
        let (lo, hi) = text[1..text.len() - 1].split_once(',').unwrap();
        let bound = |s: &str, closed: bool| (!s.is_empty()).then(|| Bound { at: d(s), closed });
        Range { lo: bound(lo, text.starts_with('[')), hi: bound(hi, text.ends_with(']')) }
    }

    struct Case {
        table: Digits,
        interval: Interval,
        range: Range,
        integer: bool,
    }

    fn case(text: &str, integer: bool) -> Option<Case> {
        let mut range = finite(range(text));
        if integer {
            range = range.to_integers();
        }
        if range.is_empty() {
            return None;
        }
        // Digits of other bounds must not matter.
        let others = ["5", "123", "12", "999", "1", "25", "100001"].map(d);
        let table = Digits::new([&range.lo, &range.hi].into_iter().flatten().map(|b| b.at.clone()).chain(others));
        Some(Case { interval: Interval::new(&range, integer, &table), table, range, integer })
    }

    fn state(text: &str, table: &Digits) -> Option<Num> {
        let mut bytes = text.bytes();
        let first = Num::first(bytes.next()?, table)?;
        bytes.try_fold(first, |n, b| after(&n, b, table))
    }

    /// All literals over a small alphabet up to a length.
    fn literals(alphabet: &str, len: usize) -> Vec<String> {
        let mut all = vec![String::new()];
        let mut from = 0;
        for _ in 0..len {
            let to = all.len();
            for i in from..to {
                all.extend(alphabet.chars().map(|c| format!("{}{c}", all[i])).collect::<Vec<_>>());
            }
            from = to;
        }
        all
    }

    fn plain_form(text: &str, integer: bool) -> bool {
        !text.contains(['e', 'E']) && !(integer && text.contains('.')) && !(text.starts_with('-') && d(text).is_zero())
    }

    const RANGES: [&str; 31] = [
        "(,)",
        "[0,)",
        "(0,)",
        "(,0]",
        "(,0)",
        "[0,0]",
        "[1,5]",
        "(1,5)",
        "[10,20]",
        "(10,20)",
        "[5,100]",
        "(5,100)",
        "[0,100)",
        "[99,101]",
        "(99,101)",
        "[-5,5]",
        "(-5,5)",
        "[-20,-10]",
        "(-20,-10)",
        "[-0.5,0.25]",
        "[0.1,0.2]",
        "(0.1,0.2)",
        "[0.05,0.051]",
        "[12.3,12.31]",
        "(0,0.001]",
        "[1000,1000]",
        "[-1000,-999.5)",
        "[1.5,1.5]",
        "[120,1e4)",
        "(0,1e-3)",
        "[1e2,1.01e2]",
    ];

    #[test]
    fn a_literal_is_accepted_if_its_value_is_in_range() {
        let texts = literals("-0125.e", 5);
        let mut accepted = 0;
        for text in RANGES {
            for integer in [false, true] {
                let Some(case) = case(text, integer) else { continue };
                for literal in &texts {
                    let value = Value::parse(literal).ok();
                    let state = state(literal, &case.table).filter(Num::may_end);
                    assert_eq!(value.is_some(), state.is_some(), "{literal}");
                    let (Some(Value::Number(value)), Some(state)) = (value, state) else { continue };
                    let want = case.range.contains(&value) && (!case.integer || value.is_integer());
                    assert_eq!(case.interval.accepts(&state, false), want, "{literal} in {text} integer {integer}");
                    assert_eq!(case.interval.accepts(&state, true), want && plain_form(literal, integer), "plain {literal} in {text} integer {integer}");
                    accepted += want as u32;
                }
            }
        }
        assert!(accepted > 10_000, "{accepted}");
    }

    #[test]
    fn a_prefix_is_reachable_if_it_can_be_completed() {
        let texts = literals("-0159.e+", 4);
        for text in RANGES {
            for integer in [false, true] {
                let Some(case) = case(text, integer) else { continue };
                for plain in [false, true] {
                    let reachable = |n: &Num| case.interval.reachable(n, plain);
                    let accepts = |n: &Num| case.interval.accepts(n, plain);
                    for prefix in texts.iter().skip(1) {
                        let Some(n) = state(prefix, &case.table) else { continue };
                        let found = completion(&n, &case.table, &reachable, &accepts);
                        assert_eq!(reachable(&n), found, "{prefix} in {text} integer {integer} plain {plain}");
                    }
                }
            }
        }
    }

    /// Searches for an accepted literal, breadth first. It trusts `reachable` only after two bytes:
    /// that no accepted literal has a prefix it denies is another test.
    fn completion(n: &Num, table: &Digits, reachable: &dyn Fn(&Num) -> bool, accepts: &dyn Fn(&Num) -> bool) -> bool {
        let mut front = std::collections::HashSet::from([*n]);
        for step in 0..12 {
            if front.iter().any(accepts) {
                return true;
            }
            let next = front.iter().flat_map(|n| b"0123456789.e-+".iter().filter_map(|b| after(n, *b, table)));
            front = next.filter(|n| step < 2 || reachable(n)).collect();
        }
        false
    }

    #[test]
    fn every_prefix_of_an_accepted_literal_is_reachable() {
        let texts = literals("-0159.e", 5).into_iter().chain(literals("-01239.", 6));
        let cases: Vec<Case> = RANGES.iter().flat_map(|r| [case(r, false), case(r, true)]).flatten().collect();
        for literal in texts {
            for case in &cases {
                let Some(n) = state(&literal, &case.table) else { continue };
                for plain in [false, true] {
                    if case.interval.accepts(&n, plain) {
                        for len in 1..=literal.len() {
                            let prefix = state(&literal[..len], &case.table).unwrap();
                            assert!(case.interval.reachable(&prefix, plain), "{} of {literal} in {:?} plain {plain}", &literal[..len], case.range);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn constants_have_every_form_or_the_shortest() {
        let constants = ["0", "1", "5", "10", "100", "120", "-5", "-10.5", "0.5", "0.05", "1.25", "12.5", "2e3", "1e-3"];
        let table = Digits::new(constants.iter().map(|c| d(c)));
        let texts = literals("-0125.e", 5);
        for constant in constants {
            let (value, point) = (d(constant), Point::new(&d(constant), &table));
            for literal in &texts {
                let (Ok(Value::Number(v)), Some(n)) = (Value::parse(literal), state(literal, &table)) else { continue };
                assert_eq!(point.accepts(&n, false), v == value, "{literal} is {constant}");
                assert_eq!(point.accepts(&n, true), *literal == value.to_string(), "{literal} is plainly {constant}");
            }
            for plain in [false, true] {
                for prefix in texts.iter().skip(1).filter(|t| t.len() <= 4) {
                    let Some(n) = state(prefix, &table) else { continue };
                    let found = completion(&n, &table, &|n| point.reachable(n, plain), &|n| point.accepts(n, plain));
                    assert_eq!(point.reachable(&n, plain), found, "{prefix} to {constant} plain {plain}");
                }
            }
        }
    }

    #[test]
    fn numbers_stop_at_the_largest_double() {
        let case = case("(,)", false).unwrap();
        let ok = |text: &str| state(text, &case.table).is_some_and(|n| case.interval.accepts(&n, false));
        assert!(ok("1.7976931348623157e308") && ok("-1.7976931348623157E+308") && ok("1e308") && ok("1e-999999999999") && ok("0e999999999999"));
        assert!(!ok("1.7976931348623158e308") && !ok("1e309") && !ok("-1e999999999999"));
        assert!(ok(&format!("0.{}1e300", "0".repeat(1000))) && ok(&format!("1{}", "0".repeat(308))) && !ok(&format!("1{}", "0".repeat(309))));
        assert!(!case.interval.reachable(&state("1e309", &case.table).unwrap(), false));
        assert!(case.interval.reachable(&state("1e30", &case.table).unwrap(), false));
    }

    #[test]
    fn long_literals_are_compared_exactly() {
        let case = case("[0.1,1e20]", false).unwrap();
        let ok = |text: &str| state(text, &case.table).is_some_and(|n| case.interval.accepts(&n, false));
        assert!(ok("0.1") && ok("0.10000000000000000000000000000000000001") && !ok("0.09999999999999999999999999999999999999"));
        assert!(ok("100000000000000000000") && ok("99999999999999999999.99999999") && !ok("100000000000000000000.00000000000000000001"));
        assert!(ok("100000000000000000000.00000000000000000000"));
    }
}

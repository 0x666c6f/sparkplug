//! A histogram of durations in constant memory, for runs too long to keep their samples: gate
//! G-T0 of ADR-009 asks for 10⁹ exchanges, 8 GB as a list of `u64`.
//!
//! The buckets are log-linear, as in HdrHistogram. Every nanosecond below 512 has a bucket of its
//! own; above, each power of two is cut into 256 equal buckets, so a bucket is at most 1/256
//! (0.39%) as wide as its smallest value. The whole range of a `u64` takes 14,592 counters (114
//! KiB), and recording a sample touches one of them.
//!
//! Count, sum, minimum and maximum are exact. A percentile is the largest value of the bucket
//! that holds the exact nearest-rank sample (or the maximum, if that is smaller): never below the
//! exact percentile, and at most 1/256 above it. A latency gate that the histogram passes is
//! passed by the samples too.

const SUB_BITS: u32 = 8;
const BUCKETS: usize = (64 - SUB_BITS as usize + 1) << SUB_BITS;

/// A log-linear histogram of nanoseconds (see the module documentation).
#[derive(Clone, PartialEq, Eq)]
pub struct Histogram {
    counts: Box<[u64; BUCKETS]>,
    count: u64,
    sum: u128,
    min: u64,
    max: u64,
}

fn bucket(ns: u64) -> usize {
    let shift = ns.max(1).ilog2().saturating_sub(SUB_BITS);
    ((shift as usize) << SUB_BITS) + (ns >> shift) as usize
}

/// The number, from 1, of the sample that is the nearest-rank percentile at `q` of `count`. A product
/// that only the rounding of FP64 keeps from being a whole number is that number: `0.07 * 100.0` is a
/// little more than 7, and the sample is the seventh.
fn rank_of(q: f64, count: u64) -> u64 {
    let product = q * count as f64;
    let whole = product.round();
    let rank = if (product - whole).abs() <= 2.0 * f64::EPSILON * whole { whole } else { product.ceil() };
    (rank as u64).clamp(1, count)
}

/// The largest value that [`bucket`] sends to `index`.
fn upper_edge(index: usize) -> u64 {
    let shift = (index >> SUB_BITS).saturating_sub(1);
    let leading = (index - (shift << SUB_BITS)) as u64;
    (leading << shift) | ((1 << shift) - 1)
}

impl Default for Histogram {
    fn default() -> Histogram {
        let counts = vec![0u64; BUCKETS].into_boxed_slice().try_into().expect("BUCKETS counters");
        Histogram { counts, count: 0, sum: 0, min: u64::MAX, max: 0 }
    }
}

impl std::fmt::Debug for Histogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Histogram").field("count", &self.count).field("min", &self.min()).field("max", &self.max()).finish_non_exhaustive()
    }
}

impl Histogram {
    /// How far above the exact percentile [`percentile`](Self::percentile) can be, relative to it.
    pub const RELATIVE_ERROR: f64 = 1.0 / (1u64 << SUB_BITS) as f64;

    pub fn new() -> Histogram {
        Histogram::default()
    }

    pub fn record(&mut self, ns: u64) {
        self.counts[bucket(ns)] += 1;
        self.count += 1;
        self.sum += u128::from(ns);
        self.min = self.min.min(ns);
        self.max = self.max.max(ns);
    }

    /// Adds the samples of `other`: the parts of a run, or its rails, as one distribution.
    pub fn merge(&mut self, other: &Histogram) {
        for (ours, theirs) in self.counts.iter_mut().zip(other.counts.iter()) {
            *ours += theirs;
        }
        self.count += other.count;
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Samples recorded.
    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn min(&self) -> Option<u64> {
        (self.count > 0).then_some(self.min)
    }

    pub fn max(&self) -> Option<u64> {
        (self.count > 0).then_some(self.max)
    }

    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum as f64 / self.count as f64)
    }

    /// The nearest-rank percentile at `q` in 0..=1: at least the exact one, at most
    /// [`RELATIVE_ERROR`](Self::RELATIVE_ERROR) above it. Below 0 it is that at 0, above 1 that at 1.
    /// `None` without samples, and for a `q` that is not a number.
    pub fn percentile(&self, q: f64) -> Option<u64> {
        if self.count == 0 || q.is_nan() {
            return None;
        }
        let rank = rank_of(q, self.count);
        let mut seen = 0;
        let index = self.counts.iter().position(|&n| {
            seen += n;
            seen >= rank
        });
        index.map(|index| upper_edge(index).min(self.max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buckets_partition_the_whole_range() {
        assert_eq!((bucket(0), bucket(511), bucket(512), bucket(u64::MAX)), (0, 511, 512, BUCKETS - 1));
        for index in 0..BUCKETS {
            let top = upper_edge(index);
            assert_eq!(bucket(top), index, "the largest value of bucket {index}");
            if index + 1 < BUCKETS {
                assert_eq!(bucket(top + 1), index + 1, "the smallest value of bucket {}", index + 1);
                let (bottom, width) = (top + 1, upper_edge(index + 1) - top);
                assert!(width == 1 || width as f64 <= Histogram::RELATIVE_ERROR * bottom as f64, "bucket {} is {width} ns wide at {bottom} ns", index + 1);
            }
        }
    }

    /// Against the sorted samples, over distributions with the shapes a link has: a tight median,
    /// a heavy tail, a few stalls of milliseconds.
    #[test]
    fn percentiles_bound_the_exact_ones_from_above() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (name, scale) in [("sub-microsecond", 120u64), ("a socket", 9_700), ("a slow link", 3_000_000)] {
            let mut samples: Vec<u64> = (0..40_000)
                .map(|i| {
                    let body = scale + next() % (scale / 4);
                    let tail = if i % 97 == 0 { scale << (next() % 9) } else { 0 };
                    body + tail
                })
                .collect();
            let mut h = Histogram::new();
            samples.iter().for_each(|&ns| h.record(ns));
            samples.sort_unstable();
            for q in [0.0, 0.001, 0.25, 0.5, 0.9, 0.99, 0.999, 0.9999, 1.0] {
                let exact = samples[((q * samples.len() as f64).ceil() as usize).clamp(1, samples.len()) - 1];
                let ours = h.percentile(q).unwrap();
                assert!(exact <= ours && (ours - exact) as f64 <= Histogram::RELATIVE_ERROR * exact as f64, "{name}, q {q}: {ours} for {exact}");
            }
            let mean = samples.iter().map(|&x| x as f64).sum::<f64>() / samples.len() as f64;
            assert!((h.mean().unwrap() - mean).abs() <= 1e-9 * mean, "{name}");
            assert_eq!((h.count(), h.min(), h.max()), (40_000, samples.first().copied(), samples.last().copied()), "{name}");
        }
    }

    #[test]
    fn no_samples_have_no_statistics_and_one_sample_is_every_percentile() {
        let mut h = Histogram::new();
        assert_eq!((h.count(), h.min(), h.max(), h.mean(), h.percentile(0.5)), (0, None, None, None, None));
        h.record(1_234_567);
        for q in [0.0, 0.5, 0.999, 1.0] {
            assert_eq!(h.percentile(q), Some(1_234_567), "clipped to the maximum, which is exact");
        }
        h.record(u64::MAX);
        assert_eq!((h.percentile(1.0), h.mean()), (Some(u64::MAX), Some((u64::MAX as f64 + 1_234_567.0) / 2.0)));
    }

    /// Below 512 ns the histogram is exact, and here sample number k takes k ns: the answer is the rank.
    #[test]
    fn rounding_does_not_move_a_percentile_to_the_next_sample() {
        for n in [1u64, 3, 10, 50, 100, 250, 511] {
            let mut h = Histogram::new();
            (1..=n).for_each(|ns| h.record(ns));
            for percent in 0..=100 {
                assert_eq!(h.percentile(percent as f64 / 100.0), Some((percent * n).div_ceil(100).max(1)), "p{percent} of {n} samples");
            }
        }
        // Just above a whole number is above it: the last of 10⁹ samples, not the one before.
        assert_eq!((rank_of(0.999_999_999, 1_000_000_000), rank_of(0.999_999_999_1, 1_000_000_000)), (999_999_999, 1_000_000_000));
    }

    #[test]
    fn a_percentile_outside_0_to_1_is_the_nearest_one_inside_and_of_no_number_there_is_none() {
        let mut h = Histogram::new();
        (1..=100).for_each(|ns| h.record(ns));
        for (q, want) in [(-0.5, 1), (f64::NEG_INFINITY, 1), (1.5, 100), (f64::INFINITY, 100)] {
            assert_eq!(h.percentile(q), Some(want), "q {q}");
        }
        assert_eq!(h.percentile(f64::NAN), None);
    }

    #[test]
    fn a_run_in_parts_is_the_same_as_a_run_in_one() {
        let (mut whole, mut parts) = (Histogram::new(), [Histogram::new(), Histogram::new(), Histogram::new()]);
        for i in 0..30_000u64 {
            let ns = 300 + (i * i) % 77_777;
            whole.record(ns);
            parts[(i % 3) as usize % 2].record(ns);
        }
        let mut merged = Histogram::new();
        parts.iter().for_each(|p| merged.merge(p));
        assert!(merged == whole, "{merged:?} against {whole:?}; the third part is empty");
    }

    /// 10⁹ samples: the counters stay exact and the statistics stay finite where a `u32` count or
    /// a `u64` sum of slow samples would not. The bulk is merged, not recorded one by one.
    #[test]
    fn a_billion_samples_are_counted_exactly() {
        let mut h = Histogram::new();
        (0..999).for_each(|_| h.record(9_700));
        h.record(30_000_000_000);
        for _ in 0..6 {
            let part = h.clone();
            (0..9).for_each(|_| h.merge(&part));
        }
        assert_eq!(h.count(), 1_000_000_000);
        assert_eq!((h.percentile(0.5), h.percentile(0.999)), (Some(9_727), Some(9_727)), "the bucket of 9,696 to 9,727 ns holds 999 in 1,000");
        assert_eq!((h.percentile(0.999_000_001), h.max()), (Some(30_000_000_000), Some(30_000_000_000)));
        assert!((h.mean().unwrap() - (9_700.0 * 0.999 + 30_000_000.0)).abs() < 1.0);
    }
}

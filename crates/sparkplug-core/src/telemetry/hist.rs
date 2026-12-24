//! Lock-free fixed-bucket histograms and exact quantiles (ADR-007).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Upper bounds (µs, `le`) of the step and ITL histograms: 100 µs apart to 1 ms, 500 µs to 15 ms,
/// 1 ms to 40 ms, 2 ms to 100 ms and 10 ms to 150 ms.
///
/// From 5 to 150 ms no bucket is wider than a tenth of its lower bound, so a step that gets 10 %
/// slower is always counted in another one. That range holds a step of one stream (18 ms with two
/// drafts) and of 8 (44 ms with one draft, 59 ms with two), and a tick of two programs at 16.
pub const STEP_BUCKETS_US: &[u64] = &[
    50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1_000, 1_500, 2_000, 2_500, 3_000, 3_500, 4_000, 4_500, 5_000, 5_500, 6_000, 6_500, 7_000, 7_500, 8_000,
    8_500, 9_000, 9_500, 10_000, 10_500, 11_000, 11_500, 12_000, 12_500, 13_000, 13_500, 14_000, 14_500, 15_000, 16_000, 17_000, 18_000, 19_000, 20_000,
    21_000, 22_000, 23_000, 24_000, 25_000, 26_000, 27_000, 28_000, 29_000, 30_000, 31_000, 32_000, 33_000, 34_000, 35_000, 36_000, 37_000, 38_000, 39_000,
    40_000, 42_000, 44_000, 46_000, 48_000, 50_000, 52_000, 54_000, 56_000, 58_000, 60_000, 62_000, 64_000, 66_000, 68_000, 70_000, 72_000, 74_000, 76_000,
    78_000, 80_000, 82_000, 84_000, 86_000, 88_000, 90_000, 92_000, 94_000, 96_000, 98_000, 100_000, 110_000, 120_000, 130_000, 140_000, 150_000, 200_000,
    250_000, 500_000, 1_000_000,
];

/// Upper bounds (µs) of request-scale latencies: queue wait, restore, prefill, TTFT.
pub const LATENCY_BUCKETS_US: &[u64] = &[
    100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 75_000, 100_000, 150_000, 200_000, 234_000, 250_000, 300_000, 369_000, 400_000, 500_000,
    750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000, 20_000_000, 30_000_000, 60_000_000,
];

/// Batch sizes of the per-batch-size step graphs (and the largest configurable concurrency).
pub const BATCH_BUCKETS: &[u64] = &[1, 2, 4, 8, 16];

/// A histogram of `u64` observations with fixed upper bounds; every method is wait-free.
#[derive(Debug)]
pub struct Histogram {
    bounds: &'static [u64],
    /// `bounds.len() + 1` counters; the last is `+Inf`.
    counts: Box<[AtomicU64]>,
    sum: AtomicU64,
    max: AtomicU64,
}

/// A copy of a histogram, each counter read once. `count` is the sum of `counts` as they were read, so the two
/// agree also while values are recorded, and neither goes down from one copy to the next. `sum` and `max` are
/// read on their own: they may have a value more, or one less, than the buckets, of those recorded meanwhile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistSnapshot {
    pub bounds: &'static [u64],
    /// Per bucket (not cumulative), `bounds.len() + 1` entries.
    pub counts: Vec<u64>,
    pub sum: u64,
    pub count: u64,
    pub max: u64,
}

impl Histogram {
    pub fn new(bounds: &'static [u64]) -> Histogram {
        debug_assert!(bounds.windows(2).all(|w| w[0] < w[1]), "bounds must increase");
        Histogram { bounds, counts: (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect(), sum: AtomicU64::new(0), max: AtomicU64::new(0) }
    }

    pub fn observe(&self, v: u64) {
        let i = self.bounds.partition_point(|&b| b < v);
        self.counts[i].fetch_add(1, Relaxed);
        self.sum.fetch_add(v, Relaxed);
        self.max.fetch_max(v, Relaxed);
    }

    pub fn snapshot(&self) -> HistSnapshot {
        let counts: Vec<u64> = self.counts.iter().map(|c| c.load(Relaxed)).collect();
        // Not a counter of its own: read at another moment than the buckets, it would be another number than their
        // sum, and a `_count` that is not the `+Inf` bucket is no histogram to Prometheus.
        let count = counts.iter().sum();
        HistSnapshot { bounds: self.bounds, counts, sum: self.sum.load(Relaxed), count, max: self.max.load(Relaxed) }
    }
}

impl HistSnapshot {
    /// For a reader that keeps a histogram of its own, on one thread.
    pub(super) fn observe(&mut self, v: u64) {
        self.counts[self.bounds.partition_point(|&b| b < v)] += 1;
        (self.sum, self.count, self.max) = (self.sum.saturating_add(v), self.count + 1, self.max.max(v));
    }

    /// Estimated quantile `q ∈ [0, 1]` by linear interpolation inside the bucket that holds it
    /// (the same estimate as PromQL's `histogram_quantile`); the `+Inf` bucket reports `max`.
    pub fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = q.clamp(0.0, 1.0) * self.count as f64;
        let mut below = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            if c > 0 && (below + c) as f64 >= rank {
                if i == self.bounds.len() {
                    return self.max as f64;
                }
                let lo = if i == 0 { 0 } else { self.bounds[i - 1] } as f64;
                let hi = (self.bounds[i] as f64).min(self.max as f64).max(lo);
                return lo + (hi - lo) * ((rank - below as f64) / c as f64).clamp(0.0, 1.0);
            }
            below += c;
        }
        self.max as f64
    }
}

/// Exact order statistics of one request's samples (nearest rank).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Quantiles {
    pub count: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
    pub mean: u64,
}

impl Quantiles {
    pub fn of(samples: &[u64]) -> Quantiles {
        if samples.is_empty() {
            return Quantiles::default();
        }
        let mut v = samples.to_vec();
        v.sort_unstable();
        let n = v.len();
        let rank = |q: f64| v[((q * n as f64).ceil() as usize).clamp(1, n) - 1];
        Quantiles { count: n as u64, p50: rank(0.50), p95: rank(0.95), p99: rank(0.99), max: v[n - 1], mean: v.iter().sum::<u64>() / n as u64 }
    }
}

/// `µs` as decimal seconds without float noise: 500 → "0.0005", 9_500 → "0.0095", 2_000_000 → "2".
pub fn us_to_secs(us: u64) -> String {
    let (s, frac) = (us / 1_000_000, us % 1_000_000);
    if frac == 0 {
        return s.to_string();
    }
    let f = format!("{frac:06}");
    format!("{s}.{}", f.trim_end_matches('0'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observations_land_in_the_first_bucket_whose_bound_is_not_below_them() {
        let h = Histogram::new(&[10, 20, 30]);
        for v in [0, 10, 11, 20, 31, 1000] {
            h.observe(v);
        }
        let s = h.snapshot();
        assert_eq!(s.counts, vec![2, 2, 0, 2]);
        assert_eq!((s.count, s.sum, s.max), (6, 1072, 1000));
    }

    /// A page of `/metrics` is written while steps are recorded. Prometheus takes a histogram whose `+Inf` bucket
    /// is its `_count`, and whose buckets and count never go down from one scrape to the next.
    #[test]
    fn a_snapshot_taken_while_values_are_recorded_is_one_histogram() {
        use std::sync::atomic::AtomicBool;
        /// The recording threads end also when an assertion has failed.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
            }
        }
        let (h, stop) = (Histogram::new(STEP_BUCKETS_US), AtomicBool::new(false));
        std::thread::scope(|s| {
            let _stop = Stop(&stop);
            for thread in 0..3 {
                let (h, stop) = (&h, &stop);
                s.spawn(move || {
                    let mut v = thread;
                    while !stop.load(Relaxed) {
                        h.observe(v % 1_100_000);
                        v += 7_919;
                    }
                });
            }
            let (mut before, mut moved) = (h.snapshot(), 0);
            while moved < 200 {
                let now = h.snapshot();
                assert_eq!(now.counts.iter().sum::<u64>(), now.count, "the +Inf bucket is not the count");
                assert!(now.counts.iter().zip(&before.counts).all(|(now, before)| now >= before), "a bucket went down");
                assert!(now.count >= before.count && now.sum >= before.sum && now.max >= before.max);
                moved += u64::from(now.count > before.count);
                before = now;
            }
        });
        let s = h.snapshot();
        assert!(s.count >= 200 && s.counts.iter().sum::<u64>() == s.count, "{s:?}");
    }

    #[test]
    fn quantile_interpolates_inside_buckets() {
        let h = Histogram::new(&[100, 200]);
        for _ in 0..50 {
            h.observe(50);
        }
        for _ in 0..50 {
            h.observe(150);
        }
        let s = h.snapshot();
        assert_eq!(s.quantile(0.5), 100.0);
        assert_eq!(s.quantile(0.75), 125.0);
        assert_eq!(Histogram::new(&[1]).snapshot().quantile(0.5), 0.0);
        h.observe(5_000);
        assert_eq!(h.snapshot().quantile(1.0), 5_000.0, "+Inf reports the maximum");
    }

    #[test]
    fn exact_quantiles_use_the_nearest_rank() {
        let v: Vec<u64> = (1..=100).collect();
        let q = Quantiles::of(&v);
        assert_eq!((q.count, q.p50, q.p95, q.p99, q.max, q.mean), (100, 50, 95, 99, 100, 50));
        let one = Quantiles::of(&[7]);
        assert_eq!((one.p50, one.p99, one.max), (7, 7, 7));
        assert_eq!(Quantiles::of(&[]), Quantiles::default());
    }

    #[test]
    fn step_buckets_are_sub_millisecond_below_one_ms_and_half_ms_to_15_ms() {
        assert!(STEP_BUCKETS_US.windows(2).all(|w| w[0] < w[1]));
        let sub_ms: Vec<_> = STEP_BUCKETS_US.iter().filter(|&&b| b <= 1_000).collect();
        assert!(sub_ms.len() >= 10);
        for w in STEP_BUCKETS_US.windows(2).filter(|w| w[1] <= 15_000) {
            assert!(w[1] - w[0] <= 500, "{w:?}");
        }
        // The measured Track 1 TTFTs (369 ms → 234 ms) are bucket bounds, so the split is visible.
        assert!(LATENCY_BUCKETS_US.contains(&369_000) && LATENCY_BUCKETS_US.contains(&234_000));
    }

    /// A step 10 % slower than `lo < t ≤ hi` leaves the bucket for every `t` in it exactly when
    /// `hi ≤ 1.1 × lo`.
    #[test]
    fn from_5_to_150_ms_a_step_ten_percent_slower_is_in_another_bucket() {
        let range: Vec<_> = STEP_BUCKETS_US.windows(2).filter(|w| w[1] > 5_000 && w[0] < 150_000).collect();
        assert_eq!((range[0][0], range[range.len() - 1][1]), (5_000, 150_000), "both ends are bounds");
        for w in range {
            assert!(10 * w[1] <= 11 * w[0], "{w:?}");
        }
    }

    /// The median a dashboard draws (`histogram_quantile`, which knows the buckets and nothing
    /// else) follows a 10 % regression of the step times measured at 1, 4 and 8 streams, and of
    /// a tick of two programs at 16.
    #[test]
    fn the_median_step_time_follows_a_ten_percent_regression() {
        let promql_median = |us: u64| {
            let h = Histogram::new(STEP_BUCKETS_US);
            (0..1_000).for_each(|_| h.observe(us));
            let i = h.snapshot().counts.iter().position(|&c| c > 0).unwrap();
            (STEP_BUCKETS_US[i - 1] + STEP_BUCKETS_US[i]) as f64 / 2.0
        };
        for us in [18_450, 35_900, 58_600, 117_200] {
            let (before, after) = (promql_median(us), promql_median(us * 11 / 10));
            assert!((before / us as f64 - 1.0).abs() < 0.05, "{us} µs reads as {before}");
            let seen = after / before;
            assert!((1.05..1.15).contains(&seen), "{us} µs + 10 % reads as × {seen:.3}");
        }
    }

    #[test]
    fn seconds_are_formatted_exactly() {
        assert_eq!(us_to_secs(500), "0.0005");
        assert_eq!(us_to_secs(9_500), "0.0095");
        assert_eq!(us_to_secs(100), "0.0001");
        assert_eq!(us_to_secs(2_000_000), "2");
        assert_eq!(us_to_secs(1_234_567), "1.234567");
    }
}

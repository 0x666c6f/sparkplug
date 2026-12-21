//! Lock-free fixed-bucket histograms and exact quantiles (ADR-007).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Upper bounds (µs, `le`) of the step and ITL histograms: 100 µs resolution below 1 ms and 500 µs
/// resolution from 1 ms to 30 ms — the range in which an M2 step (≈ 9 ms) and its jitter live.
pub const STEP_BUCKETS_US: &[u64] = &[
    50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1_000, 1_500, 2_000, 2_500, 3_000, 3_500, 4_000, 4_500, 5_000, 5_500, 6_000, 6_500, 7_000, 7_500, 8_000,
    8_500, 9_000, 9_500, 10_000, 10_500, 11_000, 11_500, 12_000, 12_500, 13_000, 13_500, 14_000, 14_500, 15_000, 16_000, 17_000, 18_000, 19_000, 20_000,
    22_500, 25_000, 30_000, 40_000, 50_000, 75_000, 100_000, 150_000, 250_000, 500_000, 1_000_000,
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
    count: AtomicU64,
    max: AtomicU64,
}

/// A consistent-enough copy of a histogram (each counter is read once).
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
        Histogram {
            bounds,
            counts: (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect(),
            sum: AtomicU64::new(0),
            count: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, v: u64) {
        let i = self.bounds.partition_point(|&b| b < v);
        self.counts[i].fetch_add(1, Relaxed);
        self.sum.fetch_add(v, Relaxed);
        self.count.fetch_add(1, Relaxed);
        self.max.fetch_max(v, Relaxed);
    }

    pub fn snapshot(&self) -> HistSnapshot {
        HistSnapshot {
            bounds: self.bounds,
            counts: self.counts.iter().map(|c| c.load(Relaxed)).collect(),
            sum: self.sum.load(Relaxed),
            count: self.count.load(Relaxed),
            max: self.max.load(Relaxed),
        }
    }
}

impl HistSnapshot {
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

    #[test]
    fn seconds_are_formatted_exactly() {
        assert_eq!(us_to_secs(500), "0.0005");
        assert_eq!(us_to_secs(9_500), "0.0095");
        assert_eq!(us_to_secs(100), "0.0001");
        assert_eq!(us_to_secs(2_000_000), "2");
        assert_eq!(us_to_secs(1_234_567), "1.234567");
    }
}

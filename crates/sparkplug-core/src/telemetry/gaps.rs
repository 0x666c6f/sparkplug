//! Client-side inter-event gap tracking (SSE events over HTTP, or engine `Tokens` events
//! in-process): the smoothness a user actually sees, reported as p50 / p95 / p99 / max (ADR-007).
use std::time::Instant;

use super::hist::Quantiles;

/// Records the time between consecutive events of one stream.
#[derive(Debug, Clone, Default)]
pub struct GapTracker {
    last: Option<Instant>,
    gaps_us: Vec<u64>,
}

impl GapTracker {
    pub fn new() -> GapTracker {
        GapTracker::default()
    }

    /// An event arrived now.
    pub fn event(&mut self) {
        self.event_at(Instant::now());
    }

    pub fn event_at(&mut self, t: Instant) {
        if let Some(prev) = self.last {
            self.gaps_us.push(t.saturating_duration_since(prev).as_micros() as u64);
        }
        self.last = Some(t);
    }

    /// The gaps so far, in µs.
    pub fn gaps_us(&self) -> &[u64] {
        &self.gaps_us
    }

    pub fn summary(&self) -> Quantiles {
        Quantiles::of(&self.gaps_us)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn gaps_are_measured_between_consecutive_events() {
        let t0 = Instant::now();
        let mut g = GapTracker::new();
        for ms in [0u64, 10, 20, 31, 41, 90] {
            g.event_at(t0 + Duration::from_millis(ms));
        }
        assert_eq!(g.gaps_us(), &[10_000, 10_000, 11_000, 10_000, 49_000]);
        let s = g.summary();
        assert_eq!((s.count, s.p50, s.max), (5, 10_000, 49_000));
        assert_eq!(s.p99, 49_000, "one stall dominates the tail");
    }

    #[test]
    fn a_single_event_has_no_gap() {
        let mut g = GapTracker::new();
        g.event();
        assert_eq!(g.summary().count, 0);
    }
}

//! Totals that move with every step (ADR-007), for whoever turns them into rates while requests run.
//! The other counters of a request move when it ends.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Totals that move with every step. Only the engine's thread writes them, so an update is a load and a
/// store and not an atomic read-modify-write; anybody may read. Alone on 128 bytes, so that no other
/// counter shares the cache line.
#[repr(align(128))]
#[derive(Debug, Default)]
pub struct LiveCounters {
    /// Tokens emitted, the first one of an answer included. Whenever no request is active this is
    /// `EngineStats::generated_tokens`.
    pub decode_tokens: AtomicU64,
    /// Rows of the prefill passes.
    pub prefill_rows: AtomicU64,
    /// Routes that the trunk's routers kept in decode steps. Prefill and the drafter are not in it: their
    /// routers have no control block to count in.
    pub routes: AtomicU64,
    /// Rows of those steps × MoE blocks of the trunk: `routes ÷ routed_rows` is the mean number of experts
    /// a row goes to.
    pub routed_rows: AtomicU64,
    /// Positions held by the slots of the active requests. Goes down as well.
    pub kv_positions: AtomicU64,
    /// Masks that constraints made, one for each row of a window, and the time they took. Those made side by side on
    /// the engine's workers count one by one, so this can be more than the steps took.
    pub masks: AtomicU64,
    pub mask_ns: AtomicU64,
}

impl LiveCounters {
    /// For the engine's thread alone: two writers would lose counts.
    #[inline]
    pub fn add(c: &AtomicU64, n: u64) {
        c.store(c.load(Relaxed).wrapping_add(n), Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counters_share_their_cache_line_with_nothing() {
        assert_eq!((std::mem::align_of::<LiveCounters>(), std::mem::size_of::<LiveCounters>()), (128, 128));
    }

    #[test]
    fn a_counter_adds_up_and_wraps() {
        let c = LiveCounters::default();
        LiveCounters::add(&c.routes, 7);
        LiveCounters::add(&c.routes, 5);
        assert_eq!(c.routes.load(Relaxed), 12);
        c.routes.store(u64::MAX, Relaxed);
        LiveCounters::add(&c.routes, 3);
        assert_eq!(c.routes.load(Relaxed), 2);
    }
}

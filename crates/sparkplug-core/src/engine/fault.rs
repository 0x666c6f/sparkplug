//! Numeric faults (ARCHITECTURE.md §9.4): a request whose logits are not numbers ends, and the others go on.
//!
//! Every entry of a step program has its own flag, so the engine knows whose logits they were. What it cannot know is
//! why: a prompt that the model cannot take harms nobody else, but a device that computes wrong harms everybody. So
//! faults that keep coming are the engine's ([`Faults`]). A server that has known answers does not wait for that: it
//! checks them at once ([`Engine::numeric_faults`](super::Engine::numeric_faults)).
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use crate::backend::{SpkStepCtl, CTL_NUMERIC_FAULT};
use crate::error::EngineError;

const NOT_NUMBERS: &str = "non-finite logits";

/// How many numeric faults within [`WINDOW`] are the requests' own. The next one is the engine's. The usual clients try a
/// request that failed twice more by themselves, so one bad prompt of one of them does not end the server.
pub(super) const FORGIVEN: usize = 3;

/// The time in which a supervisor counts the restarts of a server (`deploy/systemd`).
pub(super) const WINDOW: Duration = Duration::from_secs(300);

/// Whether the logits of an entry were not numbers. The kernels only ever set the flag, and so nothing of its window
/// counts from there on.
pub(super) fn faulted(ctl: &SpkStepCtl) -> bool {
    ctl.flags_out & CTL_NUMERIC_FAULT != 0
}

/// What the request hears.
pub(super) fn numeric_fault() -> EngineError {
    EngineError::Numeric(NOT_NUMBERS.into())
}

/// What everybody hears once there are too many.
pub(super) fn too_many() -> EngineError {
    let minutes = WINDOW.as_secs() / 60;
    EngineError::Device(format!("{NOT_NUMBERS}, again and again: more than {FORGIVEN} times within {minutes} minutes"))
}

/// The numeric faults of the last [`WINDOW`].
#[derive(Debug, Default)]
pub(super) struct Faults {
    /// When those happened that count, in order.
    counted: SmallVec<[Instant; FORGIVEN + 1]>,
}

impl Faults {
    /// At `now` a request faulted that was admitted at `admitted`. Whether that is one too many.
    ///
    /// What goes wrong once can hit more than one request: every one that runs, and those that began with a copy of what
    /// one of them had read, which find out at steps of their own. So a fault counts only if its request came after the
    /// last one that did.
    pub fn one_too_many(&mut self, admitted: Instant, now: Instant) -> bool {
        self.counted.retain(|at| now.saturating_duration_since(*at) < WINDOW);
        if self.counted.last().is_some_and(|&last| admitted <= last) {
            return false;
        }
        self.counted.push(now);
        self.counted.len() > FORGIVEN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The faults of requests that were admitted and faulted at these seconds; for each, whether it was one too many.
    fn verdicts(faults: &[(u64, u64)]) -> Vec<bool> {
        let (start, mut seen) = (Instant::now(), Faults::default());
        let at = |s: u64| start + Duration::from_secs(s);
        faults.iter().map(|&(admitted, faulted)| seen.one_too_many(at(admitted), at(faulted))).collect()
    }

    #[test]
    fn three_faults_are_the_requests_own_and_the_fourth_is_the_engines() {
        assert_eq!(verdicts(&[(0, 1), (2, 3), (4, 5), (6, 7)]), [false, false, false, true]);
        assert!(matches!(numeric_fault(), EngineError::Numeric(m) if m == "non-finite logits"));
        assert!(matches!(too_many(), EngineError::Device(m) if m == "non-finite logits, again and again: more than 3 times within 5 minutes"));
    }

    #[test]
    fn faults_far_apart_never_add_up() {
        // Every 100 s: the first of any four is just out of the window when the last one comes.
        let slow: Vec<(u64, u64)> = (1..50).map(|i| (100 * i - 1, 100 * i)).collect();
        assert!(!verdicts(&slow).contains(&true));
        // A second less each time, and the fourth is one too many.
        assert_eq!(verdicts(&[(0, 1), (99, 100), (199, 200), (299, 300)]), [false, false, false, true]);
    }

    #[test]
    fn requests_that_ran_at_the_same_time_count_once() {
        // Sixteen at once, and one that was there with them and got to its first step a minute later.
        let mut faults = vec![(0, 10); 16];
        faults.push((9, 70));
        faults.extend([(80, 81), (82, 83)]);
        assert!(!verdicts(&faults).contains(&true));
        faults.push((84, 85));
        assert_eq!(verdicts(&faults).iter().position(|&v| v), Some(19), "the fourth that came by itself");
        // One that has run since before a fault long gone is not part of that any more.
        assert_eq!(verdicts(&[(5, 10), (0, 400), (401, 402), (403, 404), (405, 406)]), [false, false, false, false, true]);
    }
}

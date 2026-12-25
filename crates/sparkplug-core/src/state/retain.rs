//! Retention hints of the prefix cache: what a request says about how long its state is worth keeping.
//!
//! An agent's main conversation waits for its tools while the sub-agents it started come and go. Each
//! of them is used more recently than it is, so by the pool's own order, least recently used first, the
//! conversation that will come back is the first to lose its slot, and those that never will are kept. A
//! request can say otherwise with a [`CacheRetention`]: how much its state matters beside that of
//! others, for how long after the request has ended, and which requests belong together.
//!
//! **It is a preference.** A hint changes the order in which idle state is given up and nothing else. A
//! request always gets its slot and its memory: if every idle slot is kept by a hint, the one that
//! matters least gives way. No request is refused, delayed or failed because of what another one asked.
//!
//! **The order.** Idle state stands in one of four ranks, and gives way in this order:
//!
//! 1. [`CachePriority::Low`] while its hint lives;
//! 2. whatever has no hint, or one that has expired: today's order, to the bit;
//! 3. [`CachePriority::Normal`] with a lifetime that has not run out;
//! 4. [`CachePriority::High`] while its hint lives.
//!
//! Within a rank, the hint that expires first goes first, and of two alike, the one used longer ago.
//!
//! **What it does not take from others.** A sub-agent with work of its own comes back too, and sooner than the
//! conversation that waits for it. With too few slots for everybody, the hints would have such agents evict each other
//! at every call. So a conversation that came back and found its state gone goes after those of the third rank, with a
//! hint or without, until its last request ended a minute ago; the least recently used of them goes first. The
//! conversation that waits gives way to it, as it does without a hint. Sub-agents that come and go and miss nothing
//! change nothing. And of the checkpoints, which are fewer than the slots could fill, a hint keeps those its
//! conversation goes on from; the rest of them go as if there were no hint.
//!
//! **Its bounds.** A hint lives for its `ttl` after the request that gave it has ended, and no longer
//! than [`RetentionLimits::max_ttl`]; a priority without a `ttl` lives for
//! [`RetentionLimits::default_ttl`]. Once it has run out the state is like any other. And no group of
//! requests keeps more than [`RetentionLimits::max_slots_per_key`] slots at a time, requests without a
//! key being one group: of more, the ones of the lowest priority lose their hint, and of one priority the
//! ones used longest ago. What a request calls
//! [`CachePriority::Low`] is not counted: it gives way and holds nothing. So nobody holds a pool by
//! asking for everything.
//!
//! **It names no protocol.** `prompt_cache_key` and `prompt_cache_retention` of OpenAI's endpoints are
//! read into it by the server, and so are its own extensions. Anthropic's `cache_control` maps onto the
//! same three fields with nothing added here: `{"type": "ephemeral"}` is a `ttl` of five minutes,
//! `"ttl": "1h"` one of an hour, the priority stays [`CachePriority::Normal`], and the key is whatever
//! names the conversation to the endpoint, or none.
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Names a group of requests that belong together, such as the turns of one conversation or everything
/// one client sends. Only whether two keys are equal matters, so it is a hash of whatever the protocol
/// calls it ([`CacheKey::of`]); two names that collide share one allowance
/// ([`RetentionLimits::max_slots_per_key`]) and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CacheKey(pub u64);

impl CacheKey {
    /// The key of a name of any length: FNV-1a over its bytes, the same in every process.
    pub fn of(name: &[u8]) -> CacheKey {
        CacheKey(name.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)))
    }
}

/// How much the state of a request matters beside that of others, once it is idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum CachePriority {
    /// Given up before anything else: a sub-agent that will not be heard of again.
    Low,
    #[default]
    Normal,
    /// Given up after everything else: the conversation that will come back.
    High,
}

/// What a request says about keeping its state in the prefix cache. The default asks for nothing, and
/// a request with the default is treated exactly as one was before there were hints.
///
/// Small, `Copy` and free of any protocol: an endpoint fills in what its own fields mean and leaves the
/// rest. The pool clamps what it is given ([`RetentionLimits`]), so an endpoint need not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CacheRetention {
    /// The group the request belongs to; `None` is the group of all requests that name none. It bounds
    /// how much one group keeps, and asks for nothing by itself.
    pub key: Option<CacheKey>,
    pub priority: CachePriority,
    /// How long after the request has ended the hint lives. `None` with a priority other than
    /// [`CachePriority::Normal`] is the pool's default lifetime, and with [`CachePriority::Normal`] it asks
    /// for nothing. Zero asks for nothing, whatever the priority.
    pub ttl: Option<Duration>,
}

impl CacheRetention {
    /// Whether the hint asks for anything: a key alone does not.
    pub fn asks(&self) -> bool {
        self.ttl.map_or(self.priority != CachePriority::Normal, |ttl| !ttl.is_zero())
    }
}

/// What a pool grants of the hints it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionLimits {
    /// The longest a hint lives after its request has ended. Zero turns hints off: every request is
    /// then treated as one without.
    pub max_ttl: Duration,
    /// The lifetime of a hint that names a priority and no `ttl`; never more than `max_ttl`.
    pub default_ttl: Duration,
    /// Slots one group of requests may keep by its hints at a time; 0 is half of the pool's slots, and
    /// at least one.
    pub max_slots_per_key: u32,
}

impl Default for RetentionLimits {
    fn default() -> Self {
        RetentionLimits { max_ttl: Duration::from_secs(3_600), default_ttl: Duration::from_secs(300), max_slots_per_key: 0 }
    }
}

impl RetentionLimits {
    /// What a hint comes to under these limits; `None` if it asks for nothing, or hints are off.
    pub(super) fn grant(&self, hint: &CacheRetention) -> Option<Kept> {
        if !hint.asks() || self.max_ttl.is_zero() {
            return None;
        }
        let ttl = hint.ttl.unwrap_or(self.default_ttl).min(self.max_ttl);
        Some(Kept { key: hint.key, priority: hint.priority, ttl, until: Duration::MAX, spared: false })
    }

    /// Slots a group keeps at most, in a pool of `slots`.
    pub(super) fn slots_per_key(&self, slots: usize) -> usize {
        match self.max_slots_per_key {
            0 => (slots / 2).max(1),
            n => (n as usize).min(slots).max(1),
        }
    }
}

/// The time hints are measured in: how long it has been since some moment that does not move. A pool
/// has the machine's monotonic clock unless a test gives it one of its own.
#[derive(Clone)]
pub struct RetentionClock(Arc<dyn Fn() -> Duration + Send + Sync>);

impl RetentionClock {
    /// The machine's monotonic clock.
    pub fn monotonic() -> RetentionClock {
        let start = Instant::now();
        RetentionClock(Arc::new(move || start.elapsed()))
    }

    /// A clock that says what `now` says. It must never go back.
    pub fn from_fn(now: impl Fn() -> Duration + Send + Sync + 'static) -> RetentionClock {
        RetentionClock(Arc::new(now))
    }

    pub(super) fn now(&self) -> Duration {
        (self.0)()
    }
}

impl fmt::Debug for RetentionClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RetentionClock({:?})", self.now())
    }
}

/// The hint a slot, or a restore point of the RAM tier, has from the request that last used it, as the
/// pool granted it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Kept {
    pub key: Option<CacheKey>,
    pub priority: CachePriority,
    pub ttl: Duration,
    /// When it runs out, by the pool's clock; the end of time while its request runs.
    pub until: Duration,
    /// A child has left this conversation in its slot ([`StatePool::acquire_with`]).
    pub spared: bool,
}

/// Where idle state stands in the order of eviction: the rank, and within a rank when its hint runs
/// out. The smaller goes first.
pub(super) type Standing = (u8, Duration);

/// The standing of whatever has no hint. With nothing but this, every order is what it was without hints.
pub(super) const PLAIN: Standing = (1, Duration::ZERO);

/// The standing of a slot that holds nothing: before every hint, a low priority too, whose lifetime ends later
/// than this.
pub(super) const NOTHING_TO_LOSE: Standing = (0, Duration::ZERO);

/// How long after its last request a conversation counts as at work: longer than most tools take that an agent calls,
/// and shorter than the wait for a sub-agent.
pub(super) const AT_WORK_FOR: Duration = Duration::from_secs(60);

/// The standing of a conversation at work that has lost a slot already, beside those with hints: only a high priority goes
/// after it.
pub(super) const AT_WORK: Standing = (3, Duration::ZERO);

impl Kept {
    /// Its request has ended at `now`: the lifetime begins.
    pub fn ended(&mut self, now: Duration) {
        self.until = now.saturating_add(self.ttl);
    }

    pub fn lives(&self, now: Duration) -> bool {
        now < self.until
    }

    /// Whether it holds its state back from others at `now`. Only that is counted against a group's share: a
    /// group gives up what it calls [`CachePriority::Low`], and keeps nothing by it.
    pub fn holds(&self, now: Duration) -> bool {
        self.priority != CachePriority::Low && self.lives(now)
    }

    pub fn standing(&self, now: Duration) -> Standing {
        if !self.lives(now) {
            return PLAIN;
        }
        let rank = match self.priority {
            CachePriority::Low => 0,
            CachePriority::Normal => 2,
            CachePriority::High => 4,
        };
        (rank, self.until)
    }
}

/// The standing of what may have a hint.
pub(super) fn standing(kept: Option<&Kept>, now: Duration) -> Standing {
    kept.map_or(PLAIN, |kept| kept.standing(now))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(secs: u64) -> Duration {
        Duration::from_secs(secs)
    }

    #[test]
    fn a_hint_asks_for_something_only_with_a_priority_or_a_lifetime() {
        let key = Some(CacheKey::of(b"conversation 1"));
        assert!(!CacheRetention::default().asks());
        assert!(!CacheRetention { key, ..Default::default() }.asks(), "a key alone asks for nothing");
        assert!(!CacheRetention { ttl: Some(Duration::ZERO), ..Default::default() }.asks());
        assert!(CacheRetention { ttl: Some(s(1)), ..Default::default() }.asks());
        assert!(CacheRetention { priority: CachePriority::Low, ..Default::default() }.asks());
        assert!(CacheRetention { priority: CachePriority::High, ..Default::default() }.asks());
        // A client that says zero seconds means it, whatever its priority: the pool's own lifetime is for one that says none.
        let zero = CacheRetention { priority: CachePriority::High, ttl: Some(Duration::ZERO), ..Default::default() };
        assert!(!zero.asks() && RetentionLimits::default().grant(&zero).is_none());
    }

    #[test]
    fn keys_are_equal_for_equal_names_and_the_same_in_every_process() {
        assert_eq!(CacheKey::of(b""), CacheKey(0xcbf2_9ce4_8422_2325));
        assert_eq!(CacheKey::of(b"a"), CacheKey(0xaf63_dc4c_8601_ec8c));
        assert_eq!(CacheKey::of(b"main"), CacheKey::of(b"main"));
        assert_ne!(CacheKey::of(b"main"), CacheKey::of(b"sub"));
    }

    #[test]
    fn a_lifetime_is_clamped_and_a_priority_alone_gets_the_default_one() {
        let limits = RetentionLimits::default();
        let day = CacheRetention { ttl: Some(s(86_400)), ..Default::default() };
        assert_eq!(limits.grant(&day).unwrap().ttl, s(3_600), "no longer than the pool allows");
        let high = CacheRetention { priority: CachePriority::High, ..Default::default() };
        assert_eq!(limits.grant(&high).unwrap().ttl, s(300));
        let tight = RetentionLimits { max_ttl: s(60), ..limits };
        assert_eq!(tight.grant(&high).unwrap().ttl, s(60), "the default is bounded too");
        assert_eq!(limits.grant(&CacheRetention::default()), None);
        let off = RetentionLimits { max_ttl: Duration::ZERO, ..limits };
        assert_eq!((off.grant(&day), off.grant(&high)), (None, None), "a pool with hints turned off grants none");
    }

    #[test]
    fn half_of_the_slots_are_one_groups_to_keep_and_at_least_one() {
        let limits = RetentionLimits::default();
        assert_eq!([1, 2, 3, 8, 16].map(|slots| limits.slots_per_key(slots)), [1, 1, 1, 4, 8]);
        let three = RetentionLimits { max_slots_per_key: 3, ..limits };
        assert_eq!([1, 2, 8].map(|slots| three.slots_per_key(slots)), [1, 2, 3]);
    }

    #[test]
    fn a_hint_stands_by_its_priority_until_it_runs_out_and_then_as_if_there_were_none() {
        let limits = RetentionLimits::default();
        let grant = |priority, ttl: u64| {
            let mut kept = limits.grant(&CacheRetention { key: None, priority, ttl: Some(s(ttl)) }).unwrap();
            assert_ne!(kept.standing(s(1_000_000)), PLAIN, "it lives while its request runs");
            kept.ended(s(100));
            kept
        };
        let (low, normal, high) = (grant(CachePriority::Low, 60), grant(CachePriority::Normal, 60), grant(CachePriority::High, 30));
        let at = |now: u64| [low, normal, high].map(|kept| kept.standing(s(now)));
        assert_eq!(at(100), [(0, s(160)), (2, s(160)), (4, s(130))]);
        assert!(at(100)[0] < PLAIN && PLAIN < at(100)[1] && at(100)[1] < at(100)[2]);
        assert!(at(100)[1] < AT_WORK && AT_WORK < at(100)[2]);
        assert_eq!(at(129), at(100));
        assert_eq!(at(130), [(0, s(160)), (2, s(160)), PLAIN], "run out: like any other");
        assert_eq!(at(160), [PLAIN; 3]);
        assert_eq!(standing(None, s(5)), PLAIN);
        // Of two that stand alike, the one that runs out first goes first.
        assert!(grant(CachePriority::High, 30).standing(s(100)) < grant(CachePriority::High, 31).standing(s(100)));
    }
}

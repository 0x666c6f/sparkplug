//! What the prefix cache no longer has, as far as it can tell: the difference between a prompt that is new and one whose
//! state was given up (ADR-007).
//!
//! When nobody holds a strip of the prefix tree any more, a fingerprint of the prefix that ended there is noted, with the
//! place it was lost from. A fingerprint is 48 bits of a hash that begins with a random number of this process: neither
//! text nor tokens are kept, and nothing here leaves the process.
//!
//! The table has a fixed size, and a newer fingerprint takes the place of an older one that falls on the same entry. The
//! entry remembers that this has happened. So there are three answers: a prefix was lost, and from where; it never was;
//! or nobody knows any more.
use std::hash::{BuildHasher, Hasher};

use crate::ids::{Position, TokenId};
use crate::telemetry::{CacheLoss, LossReason};

use super::tree::STRIP;

/// Entries of the table, 4 MB of them: after 67 million tokens of lost strips the answer is still certain for three of
/// four prefixes that were never there, after 200 million for one of five.
const ENTRIES: usize = 1 << 20;

/// Where a prefix was before it was lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Place {
    Slot = 1,
    Ram = 2,
    Ssd = 3,
}

impl Place {
    fn reason(self) -> LossReason {
        match self {
            Place::Slot => LossReason::EvictedSlot,
            Place::Ram => LossReason::EvictedRam,
            Place::Ssd => LossReason::EvictedSsd,
        }
    }
}

/// What the table says of a prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trace {
    Never,
    /// Another one has its entry now, or had it.
    Perhaps,
    /// `end`: the text that was lost ended here, between two grid positions.
    Lost {
        from: Place,
        end: bool,
    },
}

/// Fingerprints of the prefixes that were lost.
pub struct LostPrefixes {
    seed: u64,
    /// 28 bits of the fingerprint; whether an entry was pushed out here; whether the text ended; the [`Place`]. 0: empty.
    table: Box<[u32]>,
}

const PLACE: u32 = 3;
const END: u32 = 4;
const CROWDED: u32 = 8;
const FLAGS: u32 = PLACE | END | CROWDED;

impl Default for LostPrefixes {
    fn default() -> LostPrefixes {
        LostPrefixes::with_entries(ENTRIES)
    }
}

impl LostPrefixes {
    /// Host memory of the table that [`LostPrefixes::default`] makes. The system gives a page of it when the first
    /// fingerprint falls there.
    pub const BYTES: u64 = (ENTRIES * size_of::<u32>()) as u64;

    /// `entries` is a power of two.
    pub fn with_entries(entries: usize) -> LostPrefixes {
        debug_assert!(entries.is_power_of_two());
        let seed = std::collections::hash_map::RandomState::new().build_hasher().finish();
        LostPrefixes { seed, table: vec![0; entries].into() }
    }

    /// The fingerprint of the empty prefix.
    pub(super) fn root(&self) -> u64 {
        self.seed
    }

    /// The entry of a fingerprint and the 28 bits that are kept of it, from bits that do not overlap.
    fn entry(&self, mark: u64) -> (usize, u32) {
        let h = (mark ^ mark >> 31).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let h = h ^ h >> 29;
        (h as usize & (self.table.len() - 1), (h >> 32) as u32 & !FLAGS)
    }

    pub fn note(&mut self, mark: u64, from: Place, end: bool) {
        let (i, tag) = self.entry(mark);
        let old = self.table[i];
        let crowded = if old == 0 || old & !FLAGS == tag { old & CROWDED } else { CROWDED };
        self.table[i] = tag | crowded | if end { END } else { 0 } | from as u32;
    }

    pub fn trace(&self, mark: u64) -> Trace {
        let (i, tag) = self.entry(mark);
        let e = self.table[i];
        let from = match e & PLACE {
            0 => return Trace::Never,
            1 => Place::Slot,
            2 => Place::Ram,
            _ => Place::Ssd,
        };
        match e & !FLAGS == tag {
            true => Trace::Lost { from, end: e & END != 0 },
            false if e & CROWDED != 0 => Trace::Perhaps,
            false => Trace::Never,
        }
    }

    /// How much of `tokens`, which come after the whole strips with the fingerprint `mark`, was lost: up to the last strip
    /// that was. A strip whose entry is another's by now does not end the search, since the fingerprint of a later one is
    /// that of all before it too.
    pub(super) fn follow(&self, mark: u64, tokens: &[TokenId]) -> Trail {
        let mut trail = Trail { tokens: 0, from: Place::Slot, rest: Rest::Perhaps };
        let (mut before, mut mark, mut new) = (mark, mark, !tokens.is_empty());
        for (n, strip) in (1..).zip(tokens.chunks_exact(STRIP)) {
            mark = extend(mark, strip);
            match self.trace(mark) {
                Trace::Lost { from, end: false } => (trail.tokens, trail.from, before, new) = (n * STRIP as Position, from, mark, false),
                Trace::Perhaps => new = false,
                _ => break,
            }
        }
        // The text that was lost may have ended within the strip after that, more than once: the longest counts.
        let mut at = before;
        let ends = (1..).zip(tokens[trail.tokens as usize..].iter().take(STRIP)).filter_map(|(n, token)| {
            at = extend(at, std::slice::from_ref(token));
            match self.trace(at) {
                Trace::Lost { from, end: true } => Some((n, from)),
                _ => None,
            }
        });
        if let Some((n, from)) = ends.last() {
            return Trail { tokens: trail.tokens + n, from, rest: Rest::New };
        }
        // Else the next strip went on differently, or ended here, or was never whole: strips do not say which.
        if new {
            trail.rest = Rest::New;
        }
        trail
    }
}

/// The fingerprint of a prefix with `tokens` after it.
pub(super) fn extend(mark: u64, tokens: &[TokenId]) -> u64 {
    tokens.iter().fold(mark, |h, &t| (h.rotate_left(23) ^ t as u64 ^ 0x9E37_79B9).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rest {
    New,
    Perhaps,
}

/// The part of a prompt that was cached once and is not any more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Trail {
    tokens: Position,
    /// The place that lost the last of it.
    from: Place,
    rest: Rest,
}

/// What the prefix cache knows of a prompt when a request brings it: how much of it is cached, and what became of the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Known {
    /// Leading tokens that are cached, whether a request can resume there or not.
    cached: Position,
    /// The cached text goes on, with other tokens than the prompt.
    parts: bool,
    /// It goes on like the prompt again after its first strip: something has changed within that.
    pub(super) alike: bool,
    /// Leading tokens that are cached, or were in a slot or the RAM tier; not less than `cached`.
    lost: Position,
    from: Place,
    rest: Rest,
    /// Leading tokens that the SSD had and lost.
    ssd: Position,
}

impl Known {
    /// `trail` starts at the last strip boundary at or before `cached`.
    pub(super) fn new(cached: Position, parts: bool, trail: Trail) -> Known {
        let lost = (cached / STRIP as Position * STRIP as Position + trail.tokens).max(cached);
        Known { cached, parts, alike: false, lost, from: trail.from, rest: trail.rest, ssd: 0 }
    }

    /// Leading tokens that are cached.
    pub fn cached(&self) -> Position {
        self.cached
    }

    /// Whether a slot or the RAM tier had most of a prompt of `len` tokens once and has lost it: so the conversation was
    /// here before. A new one can share its beginning with one that is gone, which is less.
    pub(super) fn lost_most(&self, len: Position) -> bool {
        2 * self.lost.saturating_sub(self.cached) > len
    }

    /// The SSD has the first `cached` tokens of the prompt, `parts` as above, and it had the first `lost` once. `sure`: it
    /// can tell that it never had what comes after those.
    pub fn on_ssd(&mut self, cached: Position, parts: bool, lost: Position, sure: bool) {
        if cached >= self.cached {
            self.parts = parts || self.parts && cached == self.cached;
            self.cached = cached;
        }
        self.lost = self.lost.max(self.cached);
        self.ssd = self.ssd.max(lost);
        if !sure && self.lost.max(self.ssd) == self.cached {
            self.rest = Rest::Perhaps;
        }
    }

    /// The slots have `cached` tokens of the prompt, more than the pool was shown.
    pub(crate) fn at_least(&mut self, cached: Position) {
        if cached > self.cached {
            (self.cached, self.parts) = (cached, true);
            self.lost = self.lost.max(cached);
        }
    }

    /// Why a request that resumed at `restored` reads the rest of its prompt of `len` tokens; `None` if it reads nothing but
    /// the last one.
    pub fn loss(&self, restored: Position, len: Position) -> Option<CacheLoss> {
        let last = len.saturating_sub(1);
        let mut tokens = [0; LossReason::COUNT];
        let mut part = |reason: LossReason, from: Position, to: Position| {
            tokens[reason as usize] += to.min(last).saturating_sub(from.max(restored)).min(u32::MAX as Position) as u32;
        };
        // The chat template lets every prompt begin alike. Less than a strip in common makes no two texts the same one,
        // unless they go on alike after it.
        let other = self.parts && self.cached < (STRIP as Position).min(last) && !self.alike;
        let cached = if other { 0 } else { self.cached };
        let had = if self.lost > self.cached { self.lost } else { cached };
        // What a slot loses with an SSD behind it was on the SSD as a rule, and there for longer.
        let ssd = self.ssd.max(cached);
        let lost = had.max(ssd);
        part(LossReason::NoCheckpoint, 0, cached);
        part(LossReason::EvictedSsd, cached, ssd);
        part(self.from.reason(), ssd, lost);
        let rest = if lost == cached && self.parts && !other {
            LossReason::Differs
        } else if self.rest == Rest::New && had == lost {
            LossReason::NeverSeen
        } else {
            LossReason::Unknown
        };
        part(rest, lost, len);
        (tokens != [0; LossReason::COUNT]).then(|| CacheLoss { at: self.cached.max(restored).min(len), tokens })
    }
}

#[cfg(test)]
mod tests;

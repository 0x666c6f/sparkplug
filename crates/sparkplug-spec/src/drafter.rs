//! The lookup drafter as a decode loop runs it (docs/V2_SPEC_TREE.md §7.1): before each step one
//! chain of drafts from the longest match of the sequence's suffix, cut by a [`DraftPolicy`], and
//! after the step what verification made of the chain, which calibrates the confidences the
//! economic policy cuts by.
//!
//! The engine runs it as its host drafter (feature `engine`: `sparkplug_core::engine::HostDrafter`)
//! and [`crate::replay`] runs it over recorded sequences, so what a replay measures is what the
//! engine proposes: the same queries in the same order, the same drafts, the same feedback.
//!
//! Nothing is allocated after [`LookupDrafter::new`]: the index has a fixed size and a proposal
//! is built on the stack (`tests/no_alloc.rs`).
use crate::lookup::{LookupConfig, LookupIndex, LookupMatch};
use crate::{SpecError, TokenId, MAX_ROWS};

/// How many drafts a step takes from a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftPolicy {
    /// As many as the step has room for whenever the suffix has a match.
    Fixed,
    /// The prefix of the chain that maximises tokens per second under a step model, from the
    /// calibrated confidences (as `StepModel::best_prefix` does on one Spark).
    Economic,
}

/// One lookup index and the policy that turns its matches into windows.
#[derive(Debug, Clone)]
pub struct LookupDrafter {
    index: LookupIndex,
    policy: DraftPolicy,
    max_drafts: usize,
    /// `step_ms[k]`: the time of a step of `k` drafts, for the economic policy.
    step_ms: [f64; MAX_ROWS],
    /// The match the last proposal came from, until its verification is observed.
    matched: Option<LookupMatch>,
}

impl LookupDrafter {
    /// Chains of up to `max_drafts` drafts (at most 63) from a fresh index of `lookup`, as long
    /// as each step has room for ([`DraftPolicy::Fixed`]).
    pub fn new(lookup: LookupConfig, max_drafts: usize) -> Result<Self, SpecError> {
        if max_drafts == 0 || max_drafts >= MAX_ROWS {
            return Err(SpecError::Config("1 to 63 drafts per step"));
        }
        Ok(LookupDrafter { index: LookupIndex::new(lookup)?, policy: DraftPolicy::Fixed, max_drafts, step_ms: [1.0; MAX_ROWS], matched: None })
    }

    /// Cuts each chain where tokens per second is largest when a step of `k` drafts takes
    /// `step_ms[k]` ([`DraftPolicy::Economic`]); `step_ms` covers 0 to `max_drafts` drafts.
    pub fn economic(mut self, step_ms: &[f64]) -> Result<Self, SpecError> {
        if step_ms.len() <= self.max_drafts || step_ms.len() > MAX_ROWS || step_ms.iter().any(|&ms| !(ms.is_finite() && ms > 0.0)) {
            return Err(SpecError::Config("a positive step time for 0 to max_drafts drafts"));
        }
        self.step_ms[..step_ms.len()].copy_from_slice(step_ms);
        self.policy = DraftPolicy::Economic;
        Ok(self)
    }

    pub fn policy(&self) -> DraftPolicy {
        self.policy
    }

    pub fn max_drafts(&self) -> usize {
        self.max_drafts
    }

    pub fn index(&self) -> &LookupIndex {
        &self.index
    }

    /// A new sequence: forgets the last one (the calibration stays) and indexes `prompt`.
    pub fn begin(&mut self, prompt: &[TokenId]) {
        self.index.clear();
        self.index.extend(prompt);
        self.matched = None;
    }

    /// Tokens the sequence emitted, in order.
    pub fn extend(&mut self, emitted: &[TokenId]) {
        self.index.extend(emitted);
    }

    /// Up to `out.len()` drafts for the tokens after the last one: the chain of the longest
    /// match, cut by the policy. Returns how many were written. With an empty `out` nothing is
    /// queried.
    pub fn propose(&mut self, out: &mut [TokenId]) -> usize {
        self.matched = None;
        let room = out.len().min(self.max_drafts);
        if room == 0 {
            return 0;
        }
        let Some(m) = self.index.longest_match() else { return 0 };
        let mut chain = [(0 as TokenId, 0.0f32); MAX_ROWS];
        let mut n = self.index.chain(&m, &mut chain[..room]);
        if self.policy == DraftPolicy::Economic && n > 0 {
            let mut path = [0.0f32; MAX_ROWS];
            let mut p = 1.0f32;
            for (dst, c) in path.iter_mut().zip(&chain[..n]) {
                p *= c.1;
                *dst = p;
            }
            n = economic_prefix(&self.step_ms, &path[..n]);
        }
        self.matched = Some(m);
        for (o, c) in out.iter_mut().zip(&chain[..n]) {
            *o = c.0;
        }
        n
    }

    /// What verification made of the last proposal: its `accepted` leading drafts were the
    /// tokens emitted, and `refused` tells whether the next one was tested and refused (it was
    /// not if the chain ended, or the step stopped, before it).
    pub fn observe(&mut self, accepted: usize, refused: bool) {
        if let Some(m) = self.matched.take() {
            self.index.observe_chain(m.len, accepted, refused);
        }
    }
}

/// How many of the drafts to keep so that tokens per second is largest: `path[i]` is the
/// probability that draft `i + 1` is accepted and `step_ms[k]` the time of a step with `k` drafts.
pub(crate) fn economic_prefix(step_ms: &[f64], path: &[f32]) -> usize {
    let mut best = (0usize, 1e3 / step_ms[0]);
    let mut tokens = 1.0f64;
    for (i, &p) in path.iter().enumerate() {
        tokens += p as f64;
        let rate = tokens * 1e3 / step_ms[i + 1];
        if rate > best.1 {
            best = (i + 1, rate);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drafter() -> LookupDrafter {
        LookupDrafter::new(LookupConfig { capacity: 1 << 10, ..Default::default() }, 7).unwrap()
    }

    #[test]
    fn a_repeated_sequence_is_drafted_from_its_first_occurrence() {
        let mut d = drafter();
        let text: Vec<TokenId> = (100..140).collect();
        d.begin(&text);
        d.extend(&text[..10]);
        let mut out = [0; 7];
        assert_eq!(d.propose(&mut out), 7);
        assert_eq!(out, [110, 111, 112, 113, 114, 115, 116]);
        d.observe(7, false);
        d.extend(&text[10..18]);
        assert_eq!(d.propose(&mut out[..3]), 3, "the room the step has");
        assert_eq!(out[..3], [118, 119, 120]);
    }

    #[test]
    fn no_match_no_drafts_and_no_room_no_query() {
        let mut d = drafter();
        d.begin(&[1, 2, 3, 4]);
        let mut out = [0; 7];
        assert_eq!(d.propose(&mut out), 0);
        let queries = d.index().stats().queries;
        assert_eq!(d.propose(&mut out[..0]), 0);
        assert_eq!(d.index().stats().queries, queries);
        d.observe(0, false);
    }

    #[test]
    fn feedback_reaches_the_calibration_of_the_match_length() {
        let mut d = drafter();
        let text: Vec<TokenId> = (0..64).collect();
        d.begin(&text);
        d.extend(&text[..12]);
        let mut out = [0; 7];
        assert_eq!(d.propose(&mut out), 7);
        d.observe(2, true);
        let verified: u64 = (0..crate::lookup::LEN_BUCKETS).map(|b| d.index().calibrator().observed(b).1).sum();
        let accepted: u64 = (0..crate::lookup::LEN_BUCKETS).map(|b| d.index().calibrator().observed(b).0).sum();
        assert_eq!((accepted, verified), (2, 3));
        d.observe(5, false);
        let again: u64 = (0..crate::lookup::LEN_BUCKETS).map(|b| d.index().calibrator().observed(b).1).sum();
        assert_eq!(again, 3, "a proposal is observed once");
    }

    #[test]
    fn the_economic_policy_cuts_where_the_step_model_says() {
        // A draft that is never accepted is not worth a step that costs more.
        let step_ms: Vec<f64> = (0..8).map(|k| 10.0 + k as f64).collect();
        assert_eq!(economic_prefix(&step_ms, &[0.05, 0.01]), 0);
        assert_eq!(economic_prefix(&step_ms, &[0.95, 0.9, 0.85]), 3);
        assert!(drafter().economic(&step_ms[..7]).is_err(), "no time for 7 drafts");
        assert!(drafter().economic(&step_ms).is_ok());
        assert!(LookupDrafter::new(LookupConfig::default(), 64).is_err());
    }
}

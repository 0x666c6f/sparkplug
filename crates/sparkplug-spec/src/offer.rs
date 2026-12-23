//! What a sequence offers for its next tokens out of itself (docs/V2_SPEC_TREE.md §3): the drafts
//! behind its longest match and those of a copy that broke, with the acceptance to expect of each.
//!
//! [`Copies`] holds everything these depend on: the index, what became of earlier copies and what
//! was learned about the drafts. It is a function of the tokens it was given and of the places
//! where they were looked at, so two of them that were told the same offer the same.
//!
//! Every chain on offer is compared with the tokens that were emitted, whether it ran or not: a
//! kind of match that stopped paying is taken up again when it would have paid.
use crate::acceptance::{Acceptance, Agreement, Kind, Priors};
use crate::lookup::{LookupConfig, LookupIndex, LookupMatch};
use crate::trace::{CopyTrace, Mark};
use crate::{SpecError, TokenId};

/// The most drafts one window holds: the step control block has 8 rows (`SpkStepCtl`).
pub const MAX_WINDOW_DRAFTS: usize = 7;
/// Chains a sequence can have on offer at once ([`Copies::offer`]).
pub const MAX_CHAINS: usize = 2;

/// Where a chain of drafts comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Behind the longest match.
    Match = 0,
    /// The rest of a copy that broke.
    Resumed = 1,
    /// Behind another occurrence of the suffix, which went on differently ([`Copies::other`]).
    Other = 2,
    /// The model's own drafter.
    Mtp = 3,
}

impl Source {
    pub const COUNT: usize = 4;
}

/// Drafts one after the other, each with the probability that it holds given the ones before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chain {
    pub source: Source,
    /// Tokens before the first draft that speak for it: of the match, or of the copy that came
    /// back and one more.
    pub len: u32,
    /// It is copied from what the request said it would emit ([`Copies::predict`]).
    pub predicted: bool,
    pub drafts: usize,
    pub tokens: [TokenId; MAX_WINDOW_DRAFTS],
    pub given: [f64; MAX_WINDOW_DRAFTS],
}

impl Chain {
    pub const NONE: Chain =
        Chain { source: Source::Match, len: 0, predicted: false, drafts: 0, tokens: [0; MAX_WINDOW_DRAFTS], given: [0.0; MAX_WINDOW_DRAFTS] };

    /// The probability that all of its drafts hold: 1 for none.
    pub fn holds(&self) -> f64 {
        self.given[..self.drafts].iter().product()
    }

    /// The tokens a window of its drafts is expected to emit.
    pub fn expected_tokens(&self) -> f64 {
        let mut path = 1.0;
        self.given[..self.drafts].iter().fold(1.0, |tokens, given| {
            path *= given;
            tokens + path
        })
    }
}

/// The kinds of a chain's drafts.
type Kinds = [Kind; MAX_WINDOW_DRAFTS];

/// What the drafts go by besides the longest match. Without either, no token but the last of a
/// step is looked up, unless there is a prediction whose tokens are counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Evidence {
    /// What became of the token a draft is copied from ([`Mark`]).
    pub marks: bool,
    /// Copies that broke are offered further on.
    pub resume: bool,
}

impl Default for Evidence {
    fn default() -> Self {
        Evidence { marks: true, resume: true }
    }
}

/// The lookup side of a sequence's drafter.
#[derive(Debug, Clone)]
pub struct Copies {
    index: LookupIndex,
    trace: CopyTrace,
    evidence: Evidence,
    acceptance: Acceptance,
    /// Looked up since the sequence last changed: `chains[..n]`, and the kinds of their drafts.
    known: bool,
    n: usize,
    chains: [Chain; MAX_CHAINS],
    kinds: [Kinds; MAX_CHAINS],
}

impl Copies {
    pub fn new(lookup: LookupConfig, evidence: Evidence, priors: Priors) -> Result<Self, SpecError> {
        let index = LookupIndex::new(lookup)?;
        Ok(Copies {
            trace: CopyTrace::new(&index),
            index,
            evidence,
            acceptance: Acceptance::new(priors)?,
            known: false,
            n: 0,
            chains: [Chain::NONE; MAX_CHAINS],
            kinds: [[Kind::replaced(Mark::New); MAX_WINDOW_DRAFTS]; MAX_CHAINS],
        })
    }

    pub fn index(&self) -> &LookupIndex {
        &self.index
    }

    pub fn trace(&self) -> &CopyTrace {
        &self.trace
    }

    pub fn acceptance(&self) -> &Acceptance {
        &self.acceptance
    }

    /// Bytes held outside the value itself, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        self.index.memory_bytes() + self.trace.memory_bytes()
    }

    /// Forgets the sequence. What was learned about acceptance stays.
    pub fn clear(&mut self) {
        self.index.clear();
        self.trace.clear();
        self.known = false;
    }

    /// Forgets the sequence and what was learned from it: as when it was new.
    pub fn reset(&mut self) {
        self.clear();
        self.acceptance.reset();
    }

    /// What is expected behind the last token ([`CopyTrace::predict`]): from here on it is on offer.
    pub fn predict(&mut self, prediction: &[TokenId]) {
        self.trace.predict(&mut self.index, prediction);
        self.known = false;
    }

    /// Tokens the sequence goes on with. The chains that were on offer for them, if they were
    /// looked at, are compared with them. Without a token nothing changes.
    pub fn extend(&mut self, tokens: &[TokenId]) {
        if tokens.is_empty() {
            return;
        }
        if self.known {
            for (chain, kinds) in self.chains[..self.n].iter().zip(&self.kinds) {
                for ((draft, &kind), token) in chain.tokens.iter().zip(kinds).zip(tokens) {
                    self.acceptance.observe(kind, draft == token);
                    if draft != token {
                        break;
                    }
                }
            }
            self.known = false;
        }
        if self.evidence.marks || self.evidence.resume || self.trace.predicts() {
            tokens.iter().for_each(|&t| self.trace.push(&mut self.index, t));
        } else {
            self.index.extend(tokens);
        }
    }

    /// The chains on offer for the tokens after the last one, looked up once per change of the
    /// sequence and always at full depth, so that what a deeper window would have accepted is
    /// learned from every step.
    pub fn offer(&mut self) -> &[Chain] {
        if !self.known {
            self.look_up();
            self.known = true;
        }
        &self.chains[..self.n]
    }

    /// What [`offer`](Self::offer) last returned; nothing when the sequence has changed since.
    pub fn offered(&self) -> &[Chain] {
        &self.chains[..if self.known { self.n } else { 0 }]
    }

    /// The kinds of the drafts of each chain in [`offered`](Self::offered).
    pub fn kinds(&self) -> &[Kinds] {
        &self.kinds[..self.offered().len()]
    }

    /// The chain behind the longest earlier occurrence of the suffix that went on with none of the
    /// tokens `not`: a guess for the case that those are wrong. How often its first draft is right
    /// *then* is not in `given[0]`, which is the rate of its kind at large.
    pub fn other(&self, not: &[TokenId]) -> Option<Chain> {
        let m = self.index.other_match(not)?;
        Some(self.behind(Source::Other, &m).0)
    }

    fn look_up(&mut self) {
        self.n = 0;
        let matched = self.index.longest_match();
        if let Some(m) = matched {
            self.add(self.behind(Source::Match, &m));
        }
        if let Some(r) = self.trace.resumption(&self.index).filter(|r| self.evidence.resume && matched.is_none_or(|m| m.source != r.source)) {
            let mark = self.mark(r.source);
            let first = if r.again == 0 { Kind::replaced(mark) } else { Kind::resumed(mark, r.again) };
            self.add(self.chain(Source::Resumed, r.source, 1 + r.again, first));
        }
    }

    fn add(&mut self, (chain, kinds): (Chain, Kinds)) {
        (self.chains[self.n], self.kinds[self.n]) = (chain, kinds);
        self.n += 1;
    }

    fn mark(&self, position: u64) -> Mark {
        if self.evidence.marks {
            self.trace.mark(position)
        } else {
            Mark::New
        }
    }

    /// The chain behind the match `m`.
    fn behind(&self, source: Source, m: &LookupMatch) -> (Chain, Kinds) {
        let first = self.index.token(m.source).unwrap_or_default();
        let agreement = Agreement::of(self.index.followed_by(first, m.len));
        self.chain(source, m.source, m.len, Kind::matched(agreement, self.mark(m.source), m.len))
    }

    /// The chain copied from position `from` on, behind `len` tokens that match. One that reaches
    /// the end of the sequence goes on from its own start.
    fn chain(&self, source: Source, from: u64, len: u32, first: Kind) -> (Chain, Kinds) {
        let period = self.index.len() - from;
        let mut chain = Chain { source, len, predicted: self.trace.is_predicted(from), drafts: MAX_WINDOW_DRAFTS, ..Chain::NONE };
        let mut kinds = [first; MAX_WINDOW_DRAFTS];
        for (i, kind) in kinds.iter_mut().enumerate() {
            let at = from + i as u64 % period;
            if i > 0 {
                *kind = Kind::matched(Agreement::Sole, self.mark(at), len.saturating_add(i as u32));
            }
            chain.tokens[i] = self.index.token(at).unwrap_or_default();
            chain.given[i] = self.acceptance.rate(*kind);
        }
        (chain, kinds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::trace::Predicted;

    fn copies() -> Copies {
        Copies::new(LookupConfig { capacity: 1 << 10, ..Default::default() }, Evidence::default(), Priors::default()).unwrap()
    }

    fn text(from: TokenId, n: u32) -> Vec<TokenId> {
        (from..from + n).collect()
    }

    #[test]
    fn a_match_is_offered_with_what_is_known_of_it() {
        let mut c = copies();
        assert!(c.offer().is_empty(), "nothing said yet");
        c.extend(&[5]);
        assert!(c.offer().is_empty(), "nothing repeats");
        c.clear();
        let doc = text(100, 40);
        c.extend(&doc);
        c.extend(&[900, 110, 111, 112]);
        let [chain] = c.offer() else { panic!("one chain") };
        assert_eq!((chain.source, chain.drafts, &chain.tokens[..]), (Source::Match, 7, &doc[13..20]));
        // Three tokens that occurred once, then one more matched with every draft; `113` on are new.
        let p = |len| Priors::CORPUS.0[Kind::matched(Agreement::Sole, Mark::New, len).index()] as f64;
        for (i, given) in chain.given.iter().enumerate() {
            assert!((given - p(3 + i as u32)).abs() < 1e-6, "draft {i}: {given}");
        }
    }

    #[test]
    fn a_copy_that_broke_is_offered_behind_the_change() {
        let mut c = copies();
        let doc = text(100, 40);
        c.extend(&doc);
        c.extend(&doc[10..18]);
        c.extend(&[900]);
        let [chain] = c.offer() else { panic!("the match is over, the copy is not") };
        assert_eq!((chain.source, &chain.tokens[..]), (Source::Resumed, &doc[19..26]), "`900` stands for `118`");
        assert!((chain.given[0] - 0.18).abs() < 1e-6);
        c.extend(&[119]);
        // The index finds `119` as well, at the same place: one chain.
        let [chain] = c.offer() else { panic!("one place") };
        assert_eq!((chain.source, chain.tokens[0]), (Source::Match, 120));
        // `120` occurs again elsewhere, later: the index goes there, the copy goes on.
        c.extend(&[121, 700, 120]);
        c.clear();
        c.extend(&doc);
        c.extend(&[118, 700]);
        c.extend(&doc[10..18]);
        c.extend(&[900, 118]);
        let chains = c.offer().to_vec();
        assert_eq!(chains.iter().map(|c| (c.source, c.tokens[0])).collect::<Vec<_>>(), [(Source::Match, 700), (Source::Resumed, 119)]);
    }

    #[test]
    fn a_prediction_is_on_offer_at_once() {
        let mut c = copies();
        let doc = text(100, 60);
        // The old text, a copy of it that breaks, and what the request expects: the text with one token changed.
        c.extend(&[&doc[..], &doc[30..40], &[900]].concat());
        let [broken] = *c.offer() else { panic!("the copy that broke") };
        let prediction = [&doc[..3], &[800], &doc[4..20]].concat();
        c.predict(&prediction);
        assert!(c.offered().is_empty(), "the sequence goes on elsewhere");
        let [chain, still] = *c.offer() else { panic!("two chains") };
        assert_eq!((chain.source, chain.len, &chain.tokens[..]), (Source::Match, 16, &prediction[..7]));
        assert_eq!(still, broken, "the copy is where it was");
        // Its tokens are new, the one the prompt has another for too.
        assert_eq!(c.kinds()[0], std::array::from_fn(|i| Kind::matched(Agreement::Sole, Mark::New, 16 + i as u32)));
        c.extend(&prediction);
        assert_eq!(c.trace().predicted(), Predicted { accepted: 20, rejected: 0 });
        // A sequence that is forgotten takes its prediction along.
        c.clear();
        c.extend(&doc[..5]);
        assert!(c.offer().is_empty() && c.trace().predicted() == Predicted::default());
    }

    #[test]
    fn a_prediction_is_counted_without_the_evidence_too() {
        let cfg = LookupConfig { capacity: 256, ..Default::default() };
        let mut plain = Copies::new(cfg, Evidence { marks: false, resume: false }, Priors::default()).unwrap();
        let prediction = text(300, 50);
        plain.extend(&text(100, 60));
        plain.predict(&prediction);
        for step in prediction.chunks(8) {
            let [chain] = *plain.offer() else { panic!("the prediction alone") };
            assert!(chain.tokens.starts_with(&step[..step.len().min(7)]));
            plain.extend(step);
        }
        assert_eq!(plain.trace().predicted(), Predicted { accepted: 50, rejected: 0 });
    }

    #[test]
    fn what_was_offered_is_learned_from_whether_it_ran_or_not() {
        let mut c = copies();
        let doc = text(100, 40);
        let kind = |len| Kind::matched(Agreement::Sole, Mark::New, len);
        c.extend(&doc);
        c.extend(&doc[..4]);
        let before = c.acceptance().clone();
        c.extend(&doc[4..6]);
        assert_eq!(*c.acceptance(), before, "nobody looked");
        c.offer();
        assert_eq!(c.offered().len(), 1);
        c.extend(&[doc[6], doc[7], 999]);
        assert!(c.offered().is_empty());
        // Drafts behind 6, 7 and 8 tokens: two held and one did not, of the same bucket.
        let mut want = before.clone();
        [true, true, false].iter().for_each(|&held| want.observe(kind(6), held));
        assert_eq!(*c.acceptance(), want);
        c.reset();
        assert_eq!((*c.acceptance()).clone(), before);
    }

    #[test]
    fn without_the_evidence_it_is_the_longest_match_alone() {
        let bare = Evidence { marks: false, resume: false };
        let cfg = LookupConfig { capacity: 256, ..Default::default() };
        let mut plain = Copies::new(cfg, bare, Priors::default()).unwrap();
        let mut index = LookupIndex::new(cfg).unwrap();
        let mut rng = SplitMix64(8);
        let mut offered = 0;
        for _ in 0..3_000 {
            let t = rng.below(12) as TokenId;
            plain.extend(&[t]);
            index.push(t);
            let mut want = [0; MAX_WINDOW_DRAFTS];
            let n = index.longest_match().map_or(0, |m| index.continuation(&m, &mut want));
            match plain.offer() {
                [] => assert_eq!(n, 0),
                [c] => assert_eq!((c.source, &c.tokens[..c.drafts]), (Source::Match, &want[..n])),
                _ => panic!("a second chain"),
            }
            offered += (n > 0) as u32;
        }
        assert!(offered > 2_500);
        assert_eq!(plain.trace().resumption(plain.index()), None);
    }

    /// Two that were told the same offer the same, whatever one of them held before.
    #[test]
    fn a_reset_leaves_nothing_behind() {
        let mut rng = SplitMix64(21);
        let mut used = copies();
        for round in 0..6 {
            let mut fresh = copies();
            used.reset();
            let mut seq: Vec<TokenId> = vec![];
            for step in 0..400 {
                let n = 1 + rng.below(6) as usize;
                let from = rng.below(seq.len().max(1) as u64) as usize;
                let tokens: Vec<TokenId> =
                    (0..n).map(|i| if rng.below(5) == 0 { rng.below(40) as TokenId } else { seq.get(from + i).copied().unwrap_or(7) }).collect();
                if rng.below(4) > 0 {
                    assert_eq!(used.offer(), fresh.offer(), "round {round}, step {step}");
                }
                used.extend(&tokens);
                fresh.extend(&tokens);
                seq.extend(&tokens);
            }
            assert_eq!(used.acceptance(), fresh.acceptance());
        }
    }

    /// Nothing emitted is nothing seen: what was on offer still is, and the tokens that come next are held
    /// against it.
    #[test]
    fn no_tokens_leave_everything_as_it_was() {
        let doc = text(100, 40);
        let (mut told, mut plain) = (copies(), copies());
        for c in [&mut told, &mut plain] {
            c.extend(&doc);
            c.extend(&doc[..6]);
            c.offer();
        }
        told.extend(&[]);
        assert_eq!((told.offered(), told.kinds()), (plain.offered(), plain.kinds()));
        assert_eq!(told.offered().len(), 1);
        let before = plain.acceptance().clone();
        for c in [&mut told, &mut plain] {
            c.extend(&doc[6..9]);
        }
        assert!(told.acceptance() == plain.acceptance() && *plain.acceptance() != before);
    }
}

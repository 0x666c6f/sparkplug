//! What a lookup draft is expected to be accepted with (docs/V2_SPEC_TREE.md §3.3).
//!
//! The length of the match says most of it. Two more things are known before a draft is verified:
//! how far the earlier occurrences agree on it ([`Agreement`]), and what became of the token it is
//! copied from ([`Mark`]). Every combination is a [`Kind`] with a Beta posterior of its own. Its
//! prior is what the replay corpus showed ([`Priors`]), and every observation takes some weight
//! from the ones before it, so that the rate follows the text.
use crate::lookup::{len_bucket, LEN_BUCKETS};
use crate::trace::Mark;
use crate::SpecError;

/// The weight of a prior, in observations.
const PRIOR_WEIGHT: f32 = 8.0;
/// What an observation of a kind keeps of its weight at the kind's next one: a memory of 50.
const DECAY: f32 = 0.98;

/// How far the earlier occurrences of the suffix agree on the first draft of a chain
/// ([`LookupIndex::followed_by`](crate::LookupIndex::followed_by)). It splits what match length
/// alone cannot: a two-token match seen once, and one seen thirty times with as many
/// continuations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    /// At most one occurrence. Drafts after the first are counted here too: their suffix has not
    /// been looked up.
    Sole = 0,
    /// Several, all followed by the draft.
    Unanimous = 1,
    /// At least half of them.
    Majority = 2,
    Minority = 3,
}

impl Agreement {
    pub const COUNT: usize = 4;

    /// Of `all` occurrences, `same` were followed by the draft.
    pub fn of((same, all): (u32, u32)) -> Self {
        match all {
            0 | 1 => Agreement::Sole,
            _ if same == all => Agreement::Unanimous,
            _ if same >= all.div_ceil(2) => Agreement::Majority,
            _ => Agreement::Minority,
        }
    }
}

/// What is known of a lookup draft before it is verified: the drafts counted together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kind(u8);

const MATCHED: usize = Agreement::COUNT * Mark::COUNT * LEN_BUCKETS;
const REPLACED: usize = MATCHED;
const RESUMED: usize = REPLACED + Mark::COUNT;

impl Kind {
    pub const COUNT: usize = RESUMED + Mark::COUNT * LEN_BUCKETS;

    /// The draft behind a match of `len` tokens, copied from a token marked `mark`.
    pub fn matched(agreement: Agreement, mark: Mark, len: u32) -> Kind {
        Kind(((agreement as usize * Mark::COUNT + mark as usize) * LEN_BUCKETS + len_bucket(len)) as u8)
    }

    /// The first draft behind the token that broke a copy.
    pub fn replaced(mark: Mark) -> Kind {
        Kind((REPLACED + mark as usize) as u8)
    }

    /// The first draft of a copy of which `again` tokens in a row have come back.
    pub fn resumed(mark: Mark, again: u32) -> Kind {
        Kind((RESUMED + mark as usize * LEN_BUCKETS + len_bucket(again.saturating_add(1))) as u8)
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub fn all() -> impl Iterator<Item = Kind> {
        (0..Kind::COUNT as u8).map(Kind)
    }
}

/// What a draft of each kind is taken to be accepted with until the text has shown it, by
/// [`Kind::index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Priors(pub [f32; Kind::COUNT]);

impl Priors {
    /// The rates of the replay corpus, every scenario with the same weight, as
    /// `examples/tune_lookup.rs` counts them (docs/V2_LOOKUP_ACCEPTANCE.md §5.4); where it saw too
    /// few drafts of a kind, a value between those beside it. Fitted without the kind of text they
    /// are used on they do as well.
    ///
    /// They were counted with 32 occurrences examined per order. With the default of 8 some of
    /// those that depend on the agreement come out a little lower, which moves no scenario by more
    /// than 0.2 tok/s.
    ///
    /// Rows are the marks new, copied and changed; columns the buckets of match length 1, 2, 3–4,
    /// 5–8, 9–16, 17–32, 33 and more.
    pub const CORPUS: Priors = Priors::of(
        [
            // One occurrence, or a draft after the first.
            [[0.34, 0.47, 0.65, 0.79, 0.88, 0.92, 0.98], [0.50, 0.67, 0.78, 0.87, 0.94, 0.96, 0.98], [0.15, 0.22, 0.31, 0.46, 0.64, 0.75, 0.92]],
            // Unanimous, majority, minority.
            [[0.77, 0.80, 0.83, 0.88, 0.93, 0.98, 0.99], [0.56, 0.69, 0.81, 0.93, 0.97, 0.99, 0.99], [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]],
            [[0.30, 0.34, 0.38, 0.62, 0.84, 0.94, 0.97], [0.34, 0.37, 0.56, 0.77, 0.89, 0.94, 0.98], [0.19, 0.18, 0.31, 0.50, 0.68, 0.79, 0.96]],
            [[0.13, 0.20, 0.29, 0.47, 0.75, 0.93, 0.99], [0.12, 0.20, 0.36, 0.59, 0.82, 0.89, 0.98], [0.08, 0.11, 0.18, 0.38, 0.62, 0.76, 0.93]],
        ],
        [0.18, 0.23, 0.22],
        // By one more than the tokens that have come back: the first bucket stays empty.
        [[0.50, 0.54, 0.57, 0.60, 0.70, 0.72, 0.72], [0.50, 0.58, 0.68, 0.83, 0.93, 0.93, 0.93], [0.25, 0.27, 0.39, 0.39, 0.52, 0.59, 0.59]],
    );

    const fn of(
        matched: [[[f32; LEN_BUCKETS]; Mark::COUNT]; Agreement::COUNT],
        replaced: [f32; Mark::COUNT],
        resumed: [[f32; LEN_BUCKETS]; Mark::COUNT],
    ) -> Priors {
        let mut p = [0.0; Kind::COUNT];
        let mut i = 0;
        while i < p.len() {
            p[i] = if i < REPLACED {
                matched[i / (Mark::COUNT * LEN_BUCKETS)][i / LEN_BUCKETS % Mark::COUNT][i % LEN_BUCKETS]
            } else if i < RESUMED {
                replaced[i - REPLACED]
            } else {
                resumed[(i - RESUMED) / LEN_BUCKETS][(i - RESUMED) % LEN_BUCKETS]
            };
            i += 1;
        }
        Priors(p)
    }
}

impl Default for Priors {
    fn default() -> Self {
        Priors::CORPUS
    }
}

/// Accepted and verified drafts of one kind, each weighing less the longer ago it was.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Cell {
    pub(crate) accepted: f32,
    pub(crate) verified: f32,
}

impl Cell {
    pub(crate) fn fade(&mut self, decay: f32) {
        self.accepted *= decay;
        self.verified *= decay;
    }

    pub(crate) fn observe(&mut self, accepted: bool) {
        self.accepted += f32::from(u8::from(accepted));
        self.verified += 1.0;
    }

    /// The mean of the posterior.
    pub(crate) fn rate(&self, prior: f32) -> f64 {
        ((prior * PRIOR_WEIGHT + self.accepted) / (PRIOR_WEIGHT + self.verified)) as f64
    }
}

/// The acceptance of lookup drafts by kind, learned from the text as it goes.
#[derive(Debug, Clone, PartialEq)]
pub struct Acceptance {
    priors: Priors,
    cells: [Cell; Kind::COUNT],
}

impl Acceptance {
    pub fn new(priors: Priors) -> Result<Self, SpecError> {
        if priors.0.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(SpecError::Config("priors between 0 and 1"));
        }
        Ok(Acceptance { priors, cells: [Cell::default(); Kind::COUNT] })
    }

    /// Back to the priors.
    pub fn reset(&mut self) {
        self.cells = [Cell::default(); Kind::COUNT];
    }

    /// The probability that a draft of `kind` is accepted, given that the drafts before it were.
    pub fn rate(&self, kind: Kind) -> f64 {
        self.cells[kind.index()].rate(self.priors.0[kind.index()])
    }

    pub fn observe(&mut self, kind: Kind, accepted: bool) {
        let cell = &mut self.cells[kind.index()];
        cell.fade(DECAY);
        cell.observe(accepted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKS: [Mark; Mark::COUNT] = [Mark::New, Mark::Copied, Mark::Changed];

    #[test]
    fn occurrences_agree_or_do_not() {
        let of = |same, all| Agreement::of((same, all));
        assert_eq!([of(0, 0), of(1, 1), of(0, 1)], [Agreement::Sole; 3]);
        assert_eq!([of(3, 3), of(2, 4), of(1, 4)], [Agreement::Unanimous, Agreement::Majority, Agreement::Minority]);
        assert_eq!([of(3, 5), of(2, 5)], [Agreement::Majority, Agreement::Minority]);
        // Of as many as there can be.
        assert_eq!([u32::MAX, 1 << 31, (1 << 31) - 1].map(|same| of(same, u32::MAX)), [Agreement::Unanimous, Agreement::Majority, Agreement::Minority]);
    }

    #[test]
    fn every_kind_has_its_own_place() {
        let mut seen = vec![];
        for agreement in [Agreement::Sole, Agreement::Unanimous, Agreement::Majority, Agreement::Minority] {
            for mark in MARKS {
                seen.extend([1, 2, 3, 5, 9, 17, 33].map(|len| Kind::matched(agreement, mark, len)));
            }
        }
        seen.extend(MARKS.map(Kind::replaced));
        for mark in MARKS {
            seen.extend([0, 1, 2, 4, 8, 16, 32].map(|again| Kind::resumed(mark, again)));
        }
        assert_eq!(seen, Kind::all().collect::<Vec<_>>());
        assert_eq!(Kind::matched(Agreement::Sole, Mark::New, u32::MAX), Kind::matched(Agreement::Sole, Mark::New, 33));
        assert_eq!(Kind::resumed(Mark::New, u32::MAX), Kind::resumed(Mark::New, 32));
    }

    #[test]
    fn the_priors_say_what_the_evidence_is_worth() {
        let p = |kind: Kind| Priors::CORPUS.0[kind.index()];
        assert_eq!(p(Kind::matched(Agreement::Sole, Mark::Copied, 4)), 0.78);
        assert_eq!(p(Kind::matched(Agreement::Minority, Mark::Changed, 40)), 0.93);
        assert_eq!((p(Kind::replaced(Mark::Copied)), p(Kind::resumed(Mark::Copied, 1)), p(Kind::resumed(Mark::Changed, 4))), (0.23, 0.58, 0.39));
        for mark in MARKS {
            let of = |agreement| [1, 2, 3, 5, 9, 17, 33].map(|len| p(Kind::matched(agreement, mark, len)));
            for agreement in [Agreement::Sole, Agreement::Unanimous, Agreement::Majority, Agreement::Minority] {
                // Two single tokens in a row say as little as one.
                assert!(of(agreement)[1..].windows(2).all(|w| w[0] <= w[1]), "a longer match is worth more: {agreement:?} {mark:?}");
            }
            let below = |a: [f32; LEN_BUCKETS], b: [f32; LEN_BUCKETS]| a[..5].iter().zip(&b[..5]).all(|(x, y)| x < y);
            assert!(below(of(Agreement::Minority), of(Agreement::Majority)) && below(of(Agreement::Majority), of(Agreement::Unanimous)), "{mark:?}");
        }
        for len in [1, 2, 3, 5, 9, 17, 33] {
            let [new, copied, changed] = MARKS.map(|mark| p(Kind::matched(Agreement::Sole, mark, len)));
            assert!(changed < new && new <= copied, "a place that was changed before is changed again, {len} tokens");
        }
    }

    #[test]
    fn a_rate_starts_at_its_prior_and_follows_the_text() {
        let mut a = Acceptance::new(Priors::default()).unwrap();
        let (kind, other) = (Kind::matched(Agreement::Sole, Mark::New, 2), Kind::matched(Agreement::Sole, Mark::Copied, 2));
        assert!((a.rate(kind) - 0.47).abs() < 1e-6);
        (0..400).for_each(|_| a.observe(kind, true));
        // 8 observations of prior against the 50 that are remembered.
        assert!((a.rate(kind) - (0.47 * 8.0 + 50.0) / 58.0).abs() < 1e-3, "{}", a.rate(kind));
        assert!((a.rate(other) - 0.67).abs() < 1e-6, "no other kind has moved");
        (0..60).for_each(|_| a.observe(kind, false));
        assert!(a.rate(kind) < 0.35, "{}: what was true 60 drafts ago weighs less", a.rate(kind));
        a.reset();
        assert_eq!(a, Acceptance::new(Priors::default()).unwrap());
        let mut wrong = Priors::default();
        wrong.0[3] = 1.5;
        assert!(Acceptance::new(wrong).is_err());
    }
}

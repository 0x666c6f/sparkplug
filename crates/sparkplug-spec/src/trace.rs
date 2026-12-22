//! What became of the copies in a sequence (docs/V2_SPEC_TREE.md §3.3): where the text kept to the
//! longest match and where it left it, and where a copy that broke may go on.
//!
//! Two things about a draft that the length of its match does not say. A token at which the text
//! left its copy before is a place that varies — the value behind a key, the name in a template —
//! and is copied again far less often than one that was itself copied. And a copy that breaks at
//! such a place usually goes on right behind it, before two tokens of it have come back and the
//! index can find it again.
//!
//! [`CopyTrace::push`] takes the place of [`LookupIndex::push`]. It needs the longest match before
//! every token, so where no copy runs it costs a search per token. One byte per token of the ring
//! is held from the start; nothing is allocated later.
//!
//! An answer that is known beforehand, or most of it, is one more text to copy from
//! ([`CopyTrace::predict`]), and the trace tells how much of it came true.
use std::ops::Range;

use crate::lookup::LookupIndex;
use crate::TokenId;

/// A copy is one of this many tokens or more: a shorter match that ends is no copy that broke.
const COPY: u32 = 4;
/// How far behind the place a copy broke at a token of its text is looked for.
const REACH: u64 = 4;
/// Tokens that are not found there before the copy is given up.
const PATIENCE: u32 = 4;

/// What the longest match said of a token before the token was pushed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Mark {
    /// Nothing: the two tokens before it had not occurred together.
    #[default]
    New = 0,
    /// It: the token that followed the match.
    Copied = 1,
    /// Another one: the text left its copy here.
    Changed = 2,
}

impl Mark {
    pub const COUNT: usize = 3;
}

/// Where a copy that broke may go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resumption {
    /// Position of the token expected next: the first draft.
    pub source: u64,
    /// Tokens in a row that were found at their place in the copy's text again. 0 right behind the
    /// token that broke it, when that token is taken to stand for one of the text.
    pub again: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Broken {
    /// Position of the first token of the copy's text the sequence has not got to.
    at: u64,
    /// Tokens that were not found since it broke.
    missed: u32,
    again: u32,
}

/// What came of a prediction ([`CopyTrace::predict`]): of every token of it, whether the sequence said it
/// too. That depends on the tokens alone: not on the windows they were emitted in, nor on whether a
/// draft was copied from the prediction or from the same text elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Predicted {
    /// Tokens of the prediction that the sequence said while it followed the prediction: from its first
    /// token on until another one comes, and again behind two tokens that stand in it. Each counts once.
    pub accepted: u64,
    /// The others.
    pub rejected: u64,
}

/// The marks of the tokens in the ring of a [`LookupIndex`], the last copy that broke, and what came of
/// the prediction.
#[derive(Debug, Clone)]
pub struct CopyTrace {
    marks: Vec<Mark>,
    broken: Option<Broken>,
    /// Where the ring holds the prediction, and the position in it that the sequence has got to while it
    /// follows it.
    prediction: Range<u64>,
    next: Option<u64>,
    predicted: Predicted,
}

impl CopyTrace {
    /// For sequences indexed by `index`.
    pub fn new(index: &LookupIndex) -> Self {
        CopyTrace { marks: vec![Mark::New; index.config().capacity], broken: None, prediction: 0..0, next: None, predicted: Predicted::default() }
    }

    /// Bytes held, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of_val(&self.marks[..])
    }

    /// Forgets the sequence, as [`LookupIndex::clear`] does. A mark is written with its token, so
    /// none of the last sequence's is read again.
    pub fn clear(&mut self) {
        self.broken = None;
        (self.prediction, self.next, self.predicted) = (0..0, None, Predicted::default());
    }

    /// Puts `prediction` into `index` as what is expected behind the last token
    /// ([`LookupIndex::predict`]), in the place of an earlier one. Its tokens are new until the sequence
    /// says them: that they differ from the text before says nothing of what the sequence will do. The
    /// last copy that broke is where it was.
    pub fn predict(&mut self, index: &mut LookupIndex, prediction: &[TokenId]) {
        let before = index.len();
        self.prediction = index.predict(prediction);
        self.next = Some(self.prediction.start);
        for at in before..index.len() {
            *self.mark_mut(at) = Mark::New;
        }
        self.predicted = Predicted { accepted: 0, rejected: prediction.len() as u64 };
    }

    /// What came of the last prediction so far. Nothing without one.
    pub fn predicted(&self) -> Predicted {
        self.predicted
    }

    /// Whether `index` holds a prediction, whose tokens [`push`](Self::push) counts.
    pub fn predicts(&self) -> bool {
        !self.prediction.is_empty()
    }

    /// Whether the token at `position` is one of the prediction's.
    pub fn is_predicted(&self, position: u64) -> bool {
        self.prediction.contains(&position)
    }

    /// Pushes `token` to `index` and records what the longest match had said of it.
    pub fn push(&mut self, index: &mut LookupIndex, token: TokenId) {
        let said = index.current_match().filter(|m| m.len >= 2);
        let mark = match said {
            None => Mark::New,
            Some(m) if index.token(m.source) == Some(token) => Mark::Copied,
            Some(m) => {
                if m.len >= COPY {
                    self.broken = Some(Broken { at: m.source, missed: 0, again: 0 });
                }
                Mark::Changed
            }
        };
        if let Some(b) = &mut self.broken {
            match (0..REACH).find(|&j| index.token(b.at + j) == Some(token)) {
                Some(j) => (b.at, b.again) = (b.at + j + 1, b.again + 1),
                None => (b.missed, b.again) = (b.missed + 1, 0),
            }
            if b.missed > PATIENCE {
                self.broken = None;
            }
        }
        if self.predicts() {
            self.compare(index, token);
        }
        *self.mark_mut(index.len()) = mark;
        index.push(token);
    }

    /// Holds `token`, which is not in `index` yet, against the prediction. Its tokens are marked when the
    /// sequence says them, so that each counts once.
    fn compare(&mut self, index: &LookupIndex, token: TokenId) {
        let found = || index.match_within(&self.prediction).filter(|m| m.len >= 2).map(|m| m.source);
        let said = self.next.or_else(found).filter(|at| self.prediction.contains(at) && index.token(*at) == Some(token));
        self.next = said.map(|at| at + 1);
        if let Some(at) = said.filter(|&at| self.mark(at) == Mark::New) {
            *self.mark_mut(at) = Mark::Copied;
            self.predicted.accepted += 1;
            self.predicted.rejected -= 1;
        }
    }

    /// The mark of the token at `position`, which the ring holds.
    pub fn mark(&self, position: u64) -> Mark {
        self.marks[position as usize & (self.marks.len() - 1)]
    }

    fn mark_mut(&mut self, position: u64) -> &mut Mark {
        let mask = self.marks.len() - 1;
        &mut self.marks[position as usize & mask]
    }

    /// Where the last copy that broke may go on: behind the token of its text that broke it, right
    /// after it broke, and from then on only once a token of its text has come back.
    pub fn resumption(&self, index: &LookupIndex) -> Option<Resumption> {
        let b = self.broken?;
        let source = match (b.again, b.missed) {
            (0, 1) => b.at + 1,
            (0, _) => return None,
            _ => b.at,
        };
        index.token(source).map(|_| Resumption { source, again: b.again })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::LookupConfig;

    fn traced(capacity: usize) -> (LookupIndex, CopyTrace) {
        let index = LookupIndex::new(LookupConfig { capacity, ..Default::default() }).unwrap();
        let trace = CopyTrace::new(&index);
        (index, trace)
    }

    fn push(ix: &mut LookupIndex, tr: &mut CopyTrace, tokens: &[TokenId]) {
        tokens.iter().for_each(|&t| tr.push(ix, t));
    }

    #[test]
    fn a_token_is_marked_with_what_its_copy_said_of_it() {
        let (mut ix, mut tr) = traced(256);
        // A template twice, its fourth token different the second time.
        push(&mut ix, &mut tr, &[1, 2, 3, 90, 5, 6, 7]);
        push(&mut ix, &mut tr, &[1, 2, 3, 91, 5, 6, 7]);
        let marks: Vec<Mark> = (0..14).map(|p| tr.mark(p)).collect();
        use Mark::*;
        // `1 2` has to come back before the match says anything, and `5 6` behind the change.
        assert_eq!(marks, [New, New, New, New, New, New, New, New, New, Copied, Changed, New, New, Copied]);
        // The third time it breaks where it broke before.
        push(&mut ix, &mut tr, &[1, 2, 3, 92, 5]);
        assert_eq!((tr.mark(16), tr.mark(17), tr.mark(18)), (Copied, Changed, New));
        assert_eq!(tr.memory_bytes(), 256);
    }

    #[test]
    fn a_copy_that_broke_goes_on_behind_the_change() {
        let text: Vec<TokenId> = (100..130).collect();
        let after = |edit: &[TokenId]| {
            let (mut ix, mut tr) = traced(256);
            push(&mut ix, &mut tr, &text);
            push(&mut ix, &mut tr, &text[..10]);
            assert_eq!(tr.resumption(&ix), None, "it has not broken");
            push(&mut ix, &mut tr, edit);
            tr.resumption(&ix).map(|r| (r.source as usize, r.again))
        };
        assert_eq!(after(&[900]), Some((11, 0)), "a token in the place of 110: 111 is next");
        assert_eq!(after(&[900, 901]), None, "or not: wait for the text to come back");
        assert_eq!(after(&[900, 901, 902, 110]), Some((11, 1)), "three tokens put in before 110");
        assert_eq!(after(&[900, 111]), Some((12, 1)));
        assert_eq!(after(&[900, 111, 112]), Some((13, 2)));
        assert_eq!(after(&[112]), Some((13, 1)), "110 and 111 left out");
        assert_eq!(after(&[114]), Some((11, 0)), "further on than it is looked for: a change like any other");
        assert_eq!(after(&[900, 901, 902, 903, 113]), Some((14, 1)));
        assert_eq!(after(&[900, 901, 902, 903, 904]), None, "given up");
        assert_eq!(after(&[900, 901, 902, 903, 904, 110]), None, "for good");
        assert_eq!(after(&[900, 111, 901]), None, "found, and lost again");
        assert_eq!(after(&[900, 111, 901, 113]), Some((14, 1)));
    }

    #[test]
    fn three_tokens_are_no_copy() {
        let (mut ix, mut tr) = traced(64);
        push(&mut ix, &mut tr, &[1, 2, 3, 4, 5, 6, 50, 1, 2, 3, 60]);
        assert_eq!((tr.mark(10), tr.resumption(&ix)), (Mark::Changed, None));
        push(&mut ix, &mut tr, &[1, 2, 3, 4, 60]);
        assert_eq!(tr.resumption(&ix).map(|r| ix.token(r.source)), Some(Some(6)), "four are: 5 was changed, 6 is next");
    }

    /// What came of a prediction, told in a ring of 1,024 behind 20 tokens, once `said` was emitted. Where
    /// the prompt has the predicted text too, and more in front of it, it is the same.
    fn came_of(prediction: &[TokenId], said: &[TokenId]) -> (u64, u64) {
        let prompt: Vec<TokenId> = (500..520).collect();
        let came = came_behind(&prompt, prediction, said);
        for before in [&[][..], &[519], &[900]] {
            assert_eq!(came_behind(&[before, prediction, &prompt].concat(), prediction, said), came, "behind {before:?}");
        }
        came
    }

    fn came_behind(prompt: &[TokenId], prediction: &[TokenId], said: &[TokenId]) -> (u64, u64) {
        let (mut ix, mut tr) = traced(1_024);
        push(&mut ix, &mut tr, prompt);
        tr.predict(&mut ix, prediction);
        assert_eq!(tr.predicted(), Predicted { accepted: 0, rejected: prediction.len() as u64 });
        push(&mut ix, &mut tr, said);
        (tr.predicted().accepted, tr.predicted().rejected)
    }

    #[test]
    fn a_predicted_token_is_accepted_when_the_sequence_says_it() {
        let p: Vec<TokenId> = (100..200).collect();
        let edited = |from: usize, to: usize, by: &[TokenId]| [&p[..from], by, &p[to..]].concat();
        assert_eq!(came_of(&p, &p), (100, 0), "it came true");
        assert_eq!(came_of(&p, &p[..60]), (60, 40), "as far as the sequence went");
        assert_eq!(came_of(&p, &(300..400).collect::<Vec<_>>()), (0, 100));
        assert_eq!(came_of(&p, &[]), (0, 100));
        // Behind a change the copy is found again by two tokens, which it takes to know them.
        assert_eq!(came_of(&p, &edited(50, 51, &[900])), (97, 3), "one token changed");
        assert_eq!(came_of(&p, &edited(50, 50, &[900, 901])), (98, 2), "two put in");
        assert_eq!(came_of(&p, &edited(50, 60, &[])), (88, 12), "ten left out");
        assert_eq!(came_of(&p, &edited(0, 1, &[900])), (97, 3), "the first one changed");
        assert_eq!(came_of(&p, &edited(0, 0, &[900])), (98, 2), "one put in front of it, as the prompt may have it");
        // In another order, all but the first two tokens of each half that is not where it was.
        assert_eq!(came_of(&p, &[&p[50..], &p[..50]].concat()), (96, 4));
    }

    #[test]
    fn a_predicted_token_counts_once() {
        let p: Vec<TokenId> = (100..150).collect();
        assert_eq!(came_of(&p, &[&p[..], &p[..], &p[..]].concat()), (50, 0));
        let said = [&[900], &p[10..20], &p[5..20]].concat();
        assert_eq!(came_of(&p, &said), (8 + 5, 50 - 13), "12 to 19, then 7 to 11 and nothing new");
        // Text that stands twice in the prediction, said once, is one of the two.
        assert_eq!(came_of(&[&p[..], &p[..]].concat(), &p), (50, 50));
        assert_eq!(came_of(&[&p[..], &p[..]].concat(), &[&p[..], &p[..]].concat()), (100, 0));
    }

    #[test]
    fn a_prediction_is_cut_at_half_the_ring() {
        let (mut ix, mut tr) = traced(64);
        let bytes = (ix.memory_bytes(), tr.memory_bytes());
        push(&mut ix, &mut tr, &(500..520).collect::<Vec<_>>());
        let p: Vec<TokenId> = (100..200).collect();
        tr.predict(&mut ix, &p);
        push(&mut ix, &mut tr, &p);
        assert_eq!(tr.predicted(), Predicted { accepted: 32, rejected: 68 }, "the ring took 32 of them");
        assert_eq!((ix.memory_bytes(), tr.memory_bytes()), bytes);
        tr.clear();
        assert!(!tr.predicts() && tr.predicted() == Predicted::default());
    }

    /// By definition: from the first token on, and from wherever two tokens or more were found last, the
    /// positions that were right. And whatever was predicted, the rest of the trace is as it was: the copy
    /// that broke goes on.
    #[test]
    fn what_came_of_a_prediction_is_what_was_said_of_it() {
        let mut rng = SplitMix64(6);
        let (mut accepted, mut rejected) = (0, 0);
        for round in 0..200 {
            let mut ix = LookupIndex::new(LookupConfig { capacity: 256, max_chain: u32::MAX, ..Default::default() }).unwrap();
            let mut tr = CopyTrace::new(&ix);
            let mut text = |n: u64, of: u64| -> Vec<TokenId> { (0..rng.below(n) + 1).map(|_| rng.below(of) as TokenId).collect() };
            let (prompt, prediction, other) = (text(90, 9), text(150, 9), text(300, 9));
            push(&mut ix, &mut tr, &prompt);
            let broken = tr.resumption(&ix);
            tr.predict(&mut ix, &prediction);
            assert_eq!(tr.resumption(&ix), broken, "round {round}");
            let held = prompt.len() as u64..(prompt.len() + prediction.len().min(128)) as u64;
            assert!(held.clone().all(|at| tr.mark(at) == Mark::New));
            let (mut said, mut next) = (std::collections::BTreeSet::new(), Some(held.start));
            // Parts of the prediction, and other tokens between them.
            for (i, &t) in other.iter().enumerate() {
                let t = if i / 20 % 2 == 0 { prediction[(i + round) % prediction.len()] } else { t };
                let shared = |at: u64| (1..=64).take_while(|&k| ix.token(ix.len() - k).is_some_and(|t| at >= k && ix.token(at - k) == Some(t))).count();
                let longest = || held.clone().map(|at| (shared(at), at)).filter(|m| m.0 >= 2).max().map(|m| m.1);
                next = next.or_else(longest).filter(|at| held.contains(at) && ix.token(*at) == Some(t));
                said.extend(next);
                next = next.map(|at| at + 1);
                tr.push(&mut ix, t);
                let want = Predicted { accepted: said.len() as u64, rejected: (prediction.len() - said.len()) as u64 };
                assert_eq!(tr.predicted(), want, "round {round}, token {i}");
            }
            (accepted, rejected) = (accepted + tr.predicted().accepted, rejected + tr.predicted().rejected);
        }
        assert!(accepted > 2_000 && rejected > 2_000, "{accepted} and {rejected}");
    }

    /// Marks and resumptions are a function of the tokens: of a ring that has wrapped, of a trace
    /// that was cleared, and by definition.
    #[test]
    fn a_trace_depends_on_the_sequence_alone() {
        let mut rng = SplitMix64(3);
        let (mut used, mut again) = traced(64);
        push(&mut used, &mut again, &(0..500).map(|_| rng.below(5) as TokenId).collect::<Vec<_>>());
        used.clear();
        again.clear();
        let (mut ix, mut tr) = traced(64);
        let mut resumed = 0;
        for i in 0..2_000u64 {
            let source = ix.len().saturating_sub(12);
            let copied = ix.token(source).filter(|_| i > 40 && !rng.below(9).is_multiple_of(4));
            let t = copied.unwrap_or(rng.below(30) as TokenId);
            let want = match ix.longest_match() {
                Some(m) if m.len >= 2 && ix.token(m.source) == Some(t) => Mark::Copied,
                Some(m) if m.len >= 2 => Mark::Changed,
                _ => Mark::New,
            };
            tr.push(&mut ix, t);
            again.push(&mut used, t);
            assert_eq!((tr.mark(i), again.mark(i)), (want, want), "token {i}");
            assert_eq!(tr.resumption(&ix), again.resumption(&used), "token {i}");
            if let Some(r) = tr.resumption(&ix) {
                assert!((ix.floor()..ix.len()).contains(&r.source), "a token the ring holds");
                resumed += 1;
            }
        }
        assert!(resumed > 200, "{resumed} resumptions");
    }
}

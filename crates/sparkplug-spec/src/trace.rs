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

/// The marks of the tokens in the ring of a [`LookupIndex`], and the last copy that broke.
#[derive(Debug, Clone)]
pub struct CopyTrace {
    marks: Vec<Mark>,
    broken: Option<Broken>,
}

impl CopyTrace {
    /// For sequences indexed by `index`.
    pub fn new(index: &LookupIndex) -> Self {
        CopyTrace { marks: vec![Mark::New; index.config().capacity], broken: None }
    }

    /// Bytes held, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of_val(&self.marks[..])
    }

    /// Forgets the sequence, as [`LookupIndex::clear`] does. A mark is written with its token, so
    /// none of the last sequence's is read again.
    pub fn clear(&mut self) {
        self.broken = None;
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
        let slot = index.len() as usize & (self.marks.len() - 1);
        index.push(token);
        self.marks[slot] = mark;
    }

    /// The mark of the token at `position`, which the ring holds.
    pub fn mark(&self, position: u64) -> Mark {
        self.marks[position as usize & (self.marks.len() - 1)]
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

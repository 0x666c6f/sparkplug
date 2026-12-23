//! A suffix automaton over the sequence (docs/V2_SPEC_TREE.md §3.5): the other way to find the
//! longest earlier occurrence of the current suffix, kept to compare [`crate::LookupIndex`] with
//! and to check it against.
//!
//! The automaton of a sequence has a state for every class of its substrings that end at the same
//! positions. The suffix link of the state that holds the whole sequence leads to the longest
//! suffix that occurred before, so the longest match of any length, one token included, is one
//! read away after every push. Four things make it the worse index here:
//!
//! - **It cannot forget.** A state stands for substrings anywhere in the sequence, so the oldest
//!   token cannot leave as it leaves a ring: a full automaton has to be built again.
//! - **It is large.** `n` tokens take up to `2n` states and `3n` transitions, and a vocabulary of
//!   131,072 tokens needs a hash table for the transitions: 108 bytes per token of capacity,
//!   against 40 for the index.
//! - **A push has no bound.** Splitting a state copies its transitions, thousands for a token that
//!   was followed by thousands of others, and keeping the most recent occurrence walks the suffix
//!   links, which on a run of one token are as many as the run is long.
//! - **It knows one occurrence of the match, not how the others went on**, on which the drafter's
//!   confidence rests.
//!
//! Nothing is allocated after [`SuffixAutomaton::new`].
use crate::lookup::LookupMatch;
use crate::{SpecError, TokenId};

const NONE: u32 = u32::MAX;

/// Substrings that end at the same positions.
#[derive(Debug, Clone, Copy)]
struct State {
    /// The longest of them.
    len: u32,
    /// The state of the longest suffix of theirs that ends at more positions.
    link: u32,
    /// Where they ended first, and last as far as it has been followed.
    first: u32,
    last: u32,
    /// The newest of the state's transitions.
    edges: u32,
}

/// One transition: a slot of the hash table and a link of its state's list.
#[derive(Debug, Clone, Copy)]
struct Edge {
    from: u32,
    token: TokenId,
    to: u32,
    next: u32,
}

/// Which earlier occurrence of the longest match to copy from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occurrence {
    /// The first: known for nothing.
    Oldest,
    /// The last: every push walks the suffix links to keep it.
    Newest,
}

/// The suffix automaton of a sequence of up to `capacity` tokens.
#[derive(Debug, Clone)]
pub struct SuffixAutomaton {
    follow: Occurrence,
    tokens: Vec<TokenId>,
    len: usize,
    states: Vec<State>,
    used: u32,
    /// Linear probing over a power of two; `from == NONE` is free.
    edges: Vec<Edge>,
    mask: usize,
    /// The state of the whole sequence.
    whole: u32,
    /// Where the longest repeated suffix ended before this push, and its length.
    matched: Option<(u32, u32)>,
}

impl SuffixAutomaton {
    /// Room for `capacity` tokens (2 to 2²⁸): `2 × capacity` states and as many slots for
    /// transitions as keep the table at most three quarters full.
    pub fn new(capacity: usize, follow: Occurrence) -> Result<Self, SpecError> {
        if !(2..=1 << 28).contains(&capacity) {
            return Err(SpecError::Config("capacity must be 2 to 2^28 tokens"));
        }
        let slots = (4 * capacity).next_power_of_two();
        let free = Edge { from: NONE, token: 0, to: 0, next: NONE };
        let mut a = SuffixAutomaton {
            follow,
            tokens: vec![0; capacity],
            len: 0,
            states: vec![State { len: 0, link: NONE, first: 0, last: 0, edges: NONE }; 2 * capacity],
            used: 0,
            edges: vec![free; slots],
            mask: slots - 1,
            whole: 0,
            matched: None,
        };
        a.root();
        Ok(a)
    }

    fn root(&mut self) {
        self.states[0] = State { len: 0, link: NONE, first: 0, last: 0, edges: NONE };
        (self.used, self.whole, self.len, self.matched) = (1, 0, 0, None);
    }

    /// Forgets the sequence.
    pub fn clear(&mut self) {
        // Only the transitions that were made are taken back.
        for s in 0..self.used as usize {
            let mut e = self.states[s].edges;
            while e != NONE {
                let next = self.edges[e as usize].next;
                self.edges[e as usize].from = NONE;
                e = next;
            }
        }
        self.root();
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// States in use, the empty string's included: at most twice the tokens.
    pub fn states(&self) -> usize {
        self.used as usize
    }

    /// Bytes held, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of_val(&self.tokens[..]) + std::mem::size_of_val(&self.states[..]) + std::mem::size_of_val(&self.edges[..])
    }

    #[inline]
    fn slot(&self, from: u32, token: TokenId) -> usize {
        let h = ((from as u64) << 32 | token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut i = (h >> 32) as usize & self.mask;
        while self.edges[i].from != NONE && (self.edges[i].from, self.edges[i].token) != (from, token) {
            i = (i + 1) & self.mask;
        }
        i
    }

    #[inline]
    fn to(&self, from: u32, token: TokenId) -> Option<u32> {
        let e = &self.edges[self.slot(from, token)];
        (e.from != NONE).then_some(e.to)
    }

    fn connect(&mut self, from: u32, token: TokenId, to: u32) {
        let i = self.slot(from, token);
        self.edges[i] = Edge { from, token, to, next: self.states[from as usize].edges };
        self.states[from as usize].edges = i as u32;
    }

    /// Appends a token. Refused when the automaton is full: it has to be cleared and built again.
    pub fn push(&mut self, token: TokenId) -> Result<(), SpecError> {
        if self.len == self.tokens.len() {
            return Err(SpecError::Capacity("a suffix automaton forgets nothing: clear it and push again"));
        }
        let end = self.len as u32;
        self.tokens[self.len] = token;
        self.len += 1;
        let new = self.used;
        self.used += 1;
        self.states[new as usize] = State { len: end + 1, link: 0, first: end, last: end, edges: NONE };
        let mut p = self.whole;
        while p != NONE && self.to(p, token).is_none() {
            self.connect(p, token, new);
            p = self.states[p as usize].link;
        }
        if p != NONE {
            let q = self.to(p, token).expect("the loop stopped at it");
            let of_p = self.states[p as usize].len + 1;
            self.states[new as usize].link = if self.states[q as usize].len == of_p { q } else { self.split(p, token, q, of_p) };
        }
        self.whole = new;
        // The suffix link is the longest suffix that occurred before; its class is the last to
        // hear of this occurrence.
        let link = self.states[new as usize].link;
        self.matched = (link != 0).then(|| {
            let s = self.states[link as usize];
            (if self.follow == Occurrence::Newest { s.last } else { s.first }, s.len)
        });
        if self.follow == Occurrence::Newest {
            let mut s = link;
            while s != 0 && s != NONE {
                self.states[s as usize].last = end;
                s = self.states[s as usize].link;
            }
        }
        Ok(())
    }

    /// Gives the strings of `q` of up to `len` tokens, which now end at one position more, a state
    /// of their own.
    fn split(&mut self, mut p: u32, token: TokenId, q: u32, len: u32) -> u32 {
        let copy = self.used;
        self.used += 1;
        self.states[copy as usize] = State { len, edges: NONE, ..self.states[q as usize] };
        let mut e = self.states[q as usize].edges;
        while e != NONE {
            let Edge { token, to, next, .. } = self.edges[e as usize];
            self.connect(copy, token, to);
            e = next;
        }
        while p != NONE {
            let i = self.slot(p, token);
            if self.edges[i].from == NONE || self.edges[i].to != q {
                break;
            }
            self.edges[i].to = copy;
            p = self.states[p as usize].link;
        }
        self.states[q as usize].link = copy;
        copy
    }

    /// The longest suffix that occurred before, of one token or more, and the occurrence followed.
    pub fn longest_match(&self) -> Option<LookupMatch> {
        let (end, len) = self.matched?;
        Some(LookupMatch { source: end as u64 + 1, len, distance: self.len as u64 - 1 - end as u64 })
    }

    /// The tokens that followed a match, as [`crate::LookupIndex::continuation`] gives them.
    pub fn continuation(&self, m: &LookupMatch, out: &mut [TokenId]) -> usize {
        let period = m.distance.min((self.len as u64).saturating_sub(m.source));
        if period == 0 {
            return 0;
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = self.tokens[(m.source + k as u64 % period) as usize];
        }
        out.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::{LookupConfig, LookupIndex};

    /// The longest earlier occurrence of the suffix by comparing every position: its length, and
    /// where its first and its last occurrence end.
    fn oracle(seq: &[TokenId]) -> Option<(u32, usize, usize)> {
        let e = seq.len().checked_sub(1)?;
        let len = |pos: usize| (0..=pos).take_while(|&k| seq[pos - k] == seq[e - k]).count() as u32;
        let best = (0..e).map(len).max().filter(|&l| l > 0)?;
        let ends = || (0..e).filter(|&p| len(p) == best);
        Some((best, ends().min()?, ends().max()?))
    }

    /// Random text over a small alphabet with runs copied from before.
    fn text(seed: u64, alphabet: u64, n: usize) -> Vec<TokenId> {
        let mut rng = SplitMix64(seed);
        let mut seq: Vec<TokenId> = vec![];
        while seq.len() < n {
            if seq.len() > 10 && rng.below(5) == 0 {
                let from = rng.below(seq.len() as u64 - 5) as usize;
                for k in 0..rng.below(15) as usize {
                    seq.push(seq[from + k]);
                }
            }
            seq.push(rng.below(alphabet) as TokenId);
        }
        seq.truncate(n);
        seq
    }

    #[test]
    fn the_suffix_link_is_the_longest_match_there_is() {
        for (seed, alphabet) in [(1, 2), (2, 3), (3, 8), (4, 40)] {
            let seq = text(seed, alphabet, 700);
            let mut oldest = SuffixAutomaton::new(700, Occurrence::Oldest).unwrap();
            let mut newest = SuffixAutomaton::new(700, Occurrence::Newest).unwrap();
            for i in 0..seq.len() {
                oldest.push(seq[i]).unwrap();
                newest.push(seq[i]).unwrap();
                let want = oracle(&seq[..=i]);
                let got = |a: &SuffixAutomaton| a.longest_match().map(|m| (m.len, m.source as usize - 1));
                assert_eq!(got(&oldest), want.map(|(len, first, _)| (len, first)), "seed {seed}, {} tokens", i + 1);
                assert_eq!(got(&newest), want.map(|(len, _, last)| (len, last)), "seed {seed}, {} tokens", i + 1);
            }
            assert!(oldest.states() <= 2 * seq.len(), "{} states", oldest.states());
            assert!(newest.push(0).is_err(), "it is full");
        }
    }

    /// The hash index over the orders the drafter ships with finds the automaton's match, the most
    /// recent occurrence included, while it examines every occurrence and none has left its ring.
    #[test]
    fn the_hash_index_finds_the_same_match() {
        for (seed, alphabet) in [(5, 3), (6, 12), (7, 200)] {
            let seq = text(seed, alphabet, 4_000);
            let mut a = SuffixAutomaton::new(seq.len(), Occurrence::Newest).unwrap();
            let mut ix =
                LookupIndex::new(LookupConfig { capacity: 4_096, orders: [1, 2, 4, 8], max_chain: u32::MAX, max_match: 4_096, ..Default::default() }).unwrap();
            for &t in &seq {
                a.push(t).unwrap();
                ix.push(t);
                let m = a.longest_match();
                assert_eq!(ix.longest_match(), m, "seed {seed}, {} tokens", a.len());
                if let Some(m) = m {
                    let (mut x, mut y) = ([0; 9], [0; 9]);
                    assert_eq!((a.continuation(&m, &mut x), ix.continuation(&m, &mut y)), (9, 9));
                    assert_eq!(x, y);
                }
            }
        }
    }

    #[test]
    fn a_cleared_automaton_is_a_new_one() {
        let mut a = SuffixAutomaton::new(300, Occurrence::Newest).unwrap();
        let bytes = a.memory_bytes();
        assert_eq!(bytes, 300 * 4 + 600 * 20 + 2_048 * 16);
        for seed in 0..5 {
            a.clear();
            assert!(a.is_empty() && a.longest_match().is_none() && a.states() == 1);
            let mut fresh = SuffixAutomaton::new(300, Occurrence::Newest).unwrap();
            for t in text(seed, 4, 300) {
                a.push(t).unwrap();
                fresh.push(t).unwrap();
                assert_eq!(a.longest_match(), fresh.longest_match());
            }
            assert_eq!((a.states(), a.memory_bytes()), (fresh.states(), bytes));
        }
        assert!(SuffixAutomaton::new(1, Occurrence::Oldest).is_err());
        // Per token of a ring of 65,536: 4 B of token, 40 B of states, 64 B of transitions.
        assert_eq!(SuffixAutomaton::new(1 << 16, Occurrence::Oldest).unwrap().memory_bytes(), (1 << 16) * 108);
    }

    #[test]
    fn runs_and_periods() {
        let mut a = SuffixAutomaton::new(64, Occurrence::Newest).unwrap();
        for t in [7, 7, 7] {
            a.push(t).unwrap();
        }
        assert_eq!(a.longest_match(), Some(LookupMatch { source: 2, len: 2, distance: 1 }));
        let mut out = [0; 4];
        assert_eq!(a.continuation(&a.longest_match().unwrap(), &mut out), 4);
        assert_eq!(out, [7; 4]);
        a.clear();
        for t in [1, 2, 3, 1, 2, 3, 1, 2] {
            a.push(t).unwrap();
        }
        assert_eq!(a.longest_match(), Some(LookupMatch { source: 5, len: 5, distance: 3 }));
        assert_eq!(a.continuation(&a.longest_match().unwrap(), &mut out), 4);
        assert_eq!(out, [3, 1, 2, 3]);
        // A token never seen before matches nothing.
        a.push(99).unwrap();
        assert_eq!(a.longest_match(), None);
    }

    /// A match of another sequence copies from this one's tokens or not at all.
    #[test]
    fn a_match_from_elsewhere_copies_nothing_that_is_not_there() {
        let mut a = SuffixAutomaton::new(8, Occurrence::Newest).unwrap();
        [1, 2, 3, 4, 5, 1, 2].iter().for_each(|&t| a.push(t).unwrap());
        let m = a.longest_match().unwrap();
        assert_eq!((m.source, m.len, m.distance), (2, 2, 5));
        a.clear();
        [6, 7, 8, 9].iter().for_each(|&t| a.push(t).unwrap());
        let mut copy = [0; 7];
        for distance in [5, 100, u64::MAX] {
            assert_eq!((a.continuation(&LookupMatch { distance, ..m }, &mut copy), copy), (7, [8, 9, 8, 9, 8, 9, 8]));
        }
        assert_eq!(a.continuation(&LookupMatch { source: 4, ..m }, &mut copy), 0);
    }
}

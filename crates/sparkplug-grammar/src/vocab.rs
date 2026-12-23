//! Which tokens may follow: a mask over the vocabulary.
//!
//! The vocabulary is a trie, and a walk of it asks the automaton once per byte that tokens share.
//! Between strings that is quick, because JSON allows few bytes there and a refused byte cuts off
//! everything below it. Inside a string it is not: nearly the whole vocabulary may follow. But
//! there the answer hardly depends on the grammar. A token without the closing quote stays inside
//! the string, which one of a few masks says that were made with the index. The tokens with a
//! closing quote are few. What decides about them is what follows the quote, so they make a small
//! trie of those rests, which is walked from the state after the string. The same goes for the
//! strings that open within a token.
//!
//! A string that stands bare between tags has no quote. There only the tokens count that a tag ends in
//! or goes through, and these are found by their bytes ([`Between`]).
use crate::automaton::{At, Bare, Cursor, Text};
use crate::grammar::Grammar;
use crate::state::GrammarState;
use crate::tags::{contains, Tags, OPENED};
use crate::text::{after, after_bare, BROKEN, CLOSED, PLAIN, STATES};
use crate::NONE;
use std::fmt;
use std::ops::Range;
use std::sync::OnceLock;

/// Bits of a token number. The others hold the characters before a closing quote.
const TOKEN_BITS: u32 = 26;
/// Tokens with more characters before the quote are looked at one by one.
const MOST_BEFORE: usize = 62;
/// Texts that a mask looks for among the names of an object without sorting these.
const UNSORTED: usize = 16;
/// Masks by number of characters are made until no more tokens than this need more.
const FEW: usize = 512;
/// Nodes below a quote that make it worth not to walk them.
const MANY: usize = 16;

/// What a mask says in short.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allowed {
    /// How many tokens may follow.
    pub tokens: usize,
    /// Whether the text may end here.
    pub end: bool,
}

impl Allowed {
    /// Nothing can follow and the text is not complete. A grammar that
    /// [is free of dead ends](Grammar::is_free_of_dead_ends) gets here only with a vocabulary that
    /// lacks a byte it needs.
    pub fn is_dead_end(&self) -> bool {
        self.tokens == 0 && !self.end
    }
}

/// Whether a mask has a token.
#[inline]
pub fn mask_has(mask: &[u64], token: u32) -> bool {
    mask[token as usize / 64] >> (token % 64) & 1 != 0
}

/// The tokens of a mask, ascending. The iterator can be cloned, for a sampler that goes through its
/// candidates more than once.
pub fn mask_tokens(mask: &[u64]) -> impl Iterator<Item = u32> + Clone + '_ {
    mask.iter().enumerate().flat_map(|(i, word)| bits(*word).map(move |bit| i as u32 * 64 + bit))
}

/// The places of the bits that are set, ascending.
pub(crate) fn bits(word: u64) -> impl Iterator<Item = u32> + Clone {
    let some = |w: u64| Some(w).filter(|w| *w != 0);
    std::iter::successors(some(word), move |w| some(w & (w - 1))).map(u64::trailing_zeros)
}

pub(crate) fn put(mask: &mut [u64], token: u32, allowed: bool) {
    let bit = 1 << (token % 64);
    let word = &mut mask[token as usize / 64];
    *word = if allowed { *word | bit } else { *word & !bit };
}

/// Sets the bit of a token of a trie if `sets` has the bit of its small number.
#[inline]
fn put_if(t: &u32, sets: u64, mask: &mut [u64]) {
    let token = t & ((1 << TOKEN_BITS) - 1);
    mask[token as usize / 64] |= (sets >> (t >> TOKEN_BITS) & 1) << (token % 64);
}

#[derive(Debug, Clone, Copy)]
struct Node {
    /// The node after the last one below this one.
    skip: u32,
    /// Where the tokens that end here begin; they end where those of the next node begin.
    tokens: u32,
    /// For a quote with much below it, what the tokens do from there on inside a string: a number
    /// of [`VocabMaskIndex::openings`], or [`NONE`].
    opens: u32,
    depth: u16,
    byte: u8,
}

/// Byte strings by common beginnings, depth first: the first child of a node is the next node.
#[derive(Debug, Default)]
struct Trie {
    /// The last one is no node and only ends the tokens of the one before it.
    nodes: Vec<Node>,
    /// Token numbers, with a small number of the owner's above [`TOKEN_BITS`].
    tokens: Vec<u32>,
}

impl Trie {
    /// `sorted` by their bytes.
    fn new<'a>(sorted: impl Iterator<Item = (&'a [u8], u32)>) -> Trie {
        let mut trie = Trie::default();
        let (mut open, mut last): (Vec<usize>, &[u8]) = (vec![], &[]);
        let node = |trie: &Trie, depth: usize, byte: u8| Node { skip: 0, tokens: trie.tokens.len() as u32, opens: NONE, depth: depth as u16, byte };
        for (bytes, token) in sorted {
            debug_assert!(last <= bytes);
            let shared = last.iter().zip(bytes).take_while(|(a, b)| a == b).count();
            for closed in open.drain(shared..) {
                trie.nodes[closed].skip = trie.nodes.len() as u32;
            }
            for (depth, byte) in bytes.iter().enumerate().skip(shared) {
                open.push(trie.nodes.len());
                trie.nodes.push(node(&trie, depth, *byte));
            }
            trie.tokens.push(token);
            last = bytes;
        }
        for closed in open {
            trie.nodes[closed].skip = trie.nodes.len() as u32;
        }
        trie.nodes.push(node(&trie, 0, 0));
        trie
    }

    fn all(&self) -> Range<usize> {
        0..self.nodes.len() - 1
    }

    /// The nodes below one.
    fn below(&self, node: usize) -> Range<usize> {
        node + 1..self.nodes[node].skip as usize
    }

    /// Sets the bits of the tokens without bytes.
    fn set_first(&self, sets: u64, mask: &mut [u64]) {
        for t in &self.tokens[..self.nodes[0].tokens as usize] {
            put_if(t, sets, mask);
        }
    }

    /// Sets the bits of the tokens at some nodes if `sets` has the bit of their small number.
    #[inline]
    fn set(&self, from: usize, to: usize, sets: u64, mask: &mut [u64]) {
        for t in &self.tokens[self.nodes[from].tokens as usize..self.nodes[to].tokens as usize] {
            put_if(t, sets, mask);
        }
    }

    /// Visits the tokens that `bytes` begins with, and those that begin with `bytes`.
    fn along(&self, bytes: &[u8], mut visit: impl FnMut(u32)) {
        let (mut at, mut end) = (0, self.nodes.len() - 1);
        for (depth, b) in bytes.iter().enumerate() {
            while at < end && self.nodes[at].byte != *b {
                at = self.nodes[at].skip as usize;
            }
            if at >= end {
                break;
            }
            let below = self.nodes[at].skip as usize;
            let to = if depth + 1 == bytes.len() { below } else { at + 1 };
            self.tokens[self.nodes[at].tokens as usize..self.nodes[to].tokens as usize].iter().for_each(|t| visit(*t));
            (at, end) = (at + 1, below);
        }
    }

    /// Visits the tokens that `bytes` begins with, the shortest first and those with the same bytes
    /// together, with the number of these bytes. Reads no byte where no token goes on.
    fn beginnings(&self, bytes: impl IntoIterator<Item = u8>, mut visit: impl FnMut(&[u32], usize)) {
        let (mut at, mut end) = (0, self.nodes.len() - 1);
        let mut bytes = bytes.into_iter().enumerate();
        while at < end {
            let Some((depth, b)) = bytes.next() else { break };
            while at < end && self.nodes[at].byte != b {
                at = self.nodes[at].skip as usize;
            }
            if at >= end {
                break;
            }
            let tokens = self.nodes[at].tokens;
            end = self.nodes[at].skip as usize;
            at += 1;
            if tokens < self.nodes[at].tokens {
                visit(&self.tokens[tokens as usize..self.nodes[at].tokens as usize], depth + 1);
            }
        }
    }
}

/// What a walk needs of a state. Walks may be within each other: each leaves the heap and the path
/// as it found them.
struct Walk<'s> {
    grammar: &'s Grammar,
    heap: &'s mut Vec<u32>,
    path: &'s mut Vec<(Cursor, u32)>,
}

impl Walk<'_> {
    /// Whether the bytes can follow.
    fn allows(&mut self, mut from: Cursor, bytes: &[u8]) -> bool {
        let len = self.heap.len();
        let allows = bytes.iter().all(|b| self.grammar.step(self.heap, &mut from, *b));
        self.heap.truncate(len);
        allows
    }
}

/// Tokens that close a string after the same bytes.
#[derive(Debug, Clone, Copy)]
struct Content {
    /// Where the quote is, or what ends a name in a tag.
    quote: u32,
    /// The tokens, in the list of the owner.
    tokens: (u32, u32),
}

/// What tokens do inside a string: all of them from one state of its automaton, or those with a
/// common beginning after it.
#[derive(Debug, Default)]
struct Inside {
    /// The nodes of the tokens, and how many bytes of theirs come before.
    nodes: Range<usize>,
    start: usize,
    /// A mask of the tokens that stay inside the string, if they are of the whole vocabulary.
    stay: Vec<u64>,
    /// The same tokens by the number of characters they need: those they complete, and one more
    /// if they end in the middle of one. The ones that need n start at `need[n]`.
    by_need: Vec<u32>,
    need: Vec<u32>,
    /// Masks of those that need at most n characters. For the others the list does.
    at_most: Vec<Vec<u64>>,
    /// Those that close the string: what follows the quote, with the characters before it.
    close: Trie,
    /// Bit n if one of them has n characters before the quote.
    lengths: u64,
    /// The same tokens by what they have before the quote; those with n characters start at
    /// `before[n]`.
    contents: Vec<Content>,
    before: Vec<u32>,
    by_content: Vec<u32>,
    /// Those that go on to close another string.
    twice: Vec<u32>,
    /// Those with more characters before the quote than the bits have room for.
    long: Vec<u32>,
}

impl Inside {
    /// The tokens at `nodes` from their byte `start` on. `after` is the automaton of the text they are in.
    fn new(after: impl Fn(u8, u8) -> u8, state: u8, index: &VocabMaskIndex, nodes: Range<usize>, start: usize) -> Inside {
        let (from, to) = (index.all.nodes[nodes.start].tokens, index.all.nodes[nodes.end].tokens);
        let mut inside = Inside { nodes, start, ..Inside::default() };
        let mut staying: Vec<(u32, u32)> = vec![];
        // What follows the quote, the token, the characters before the quote and its place.
        let mut closing: Vec<(&[u8], u32, u32, usize)> = vec![];
        for token in &index.all.tokens[from as usize..to as usize] {
            let bytes = index.bytes(*token);
            let (mut at, mut chars) = (state, 0);
            for (i, b) in bytes.iter().enumerate().skip(start) {
                at = after(at, *b);
                if at == CLOSED {
                    closing.push((&bytes[i + 1..], *token, chars, i));
                }
                if at >= CLOSED {
                    break;
                }
                chars += (at == PLAIN) as u32;
            }
            if at < CLOSED {
                staying.push((chars + (at != PLAIN) as u32, *token));
            }
        }
        staying.sort_unstable();
        let most = staying.last().map_or(0, |(need, _)| *need);
        inside.need = (0..=most + 1).map(|n| staying.partition_point(|(need, _)| *need < n) as u32).collect();
        inside.by_need = staying.iter().map(|(_, token)| *token).collect();
        if start == 0 {
            inside.stay = vec![0; index.words()];
            inside.by_need.iter().for_each(|t| put(&mut inside.stay, *t, true));
        }
        if start == 0 && state == PLAIN {
            let mut mask = vec![0; index.words()];
            for n in 0..=most as usize {
                let (from, to) = (inside.need[n] as usize, inside.need[n + 1] as usize);
                inside.by_need[from..to].iter().for_each(|t| put(&mut mask, *t, true));
                if staying.len() - to <= FEW {
                    break;
                }
                inside.at_most.push(mask.clone());
            }
        }
        inside.long = closing.iter().filter(|c| c.2 as usize > MOST_BEFORE).map(|c| c.1).collect();
        closing.retain(|c| c.2 as usize <= MOST_BEFORE);
        inside.twice = closing.iter().filter(|c| closes_a_string(c.0)).map(|c| c.1).collect();
        inside.lengths = closing.iter().fold(0, |bits, c| bits | 1 << c.2);
        closing.sort();
        inside.close = Trie::new(closing.iter().map(|(rest, token, chars, _)| (*rest, token | chars << TOKEN_BITS)));
        let content = |c: &(&[u8], u32, u32, usize)| &index.bytes(c.1)[start..c.3];
        closing.sort_by_key(|c| (c.2, content(c)));
        for same in closing.chunk_by(|a, b| content(a) == content(b)) {
            while inside.before.len() <= same[0].2 as usize {
                inside.before.push(inside.contents.len() as u32);
            }
            let from = inside.by_content.len() as u32;
            inside.by_content.extend(same.iter().map(|c| c.1));
            inside.contents.push(Content { quote: same[0].3 as u32, tokens: (from, inside.by_content.len() as u32) });
        }
        inside.before.resize(MOST_BEFORE + 2, inside.contents.len() as u32);
        inside
    }

    /// Allows the tokens that stay inside the string and need at most so many characters. Of the
    /// whole vocabulary this is the mask, whatever it was.
    fn stay(&self, characters: u32, mask: &mut [u64]) {
        let n = characters as usize;
        let all = n + 1 >= self.need.len();
        let (fit, others) = self.by_need.split_at(if all { self.by_need.len() } else { self.need[n + 1] as usize });
        if self.stay.is_empty() {
            fit.iter().for_each(|t| put(mask, *t, true));
        } else if let Some(at_most) = self.at_most.get(n) {
            mask.copy_from_slice(at_most);
        } else if others.len() < fit.len() {
            mask.copy_from_slice(&self.stay);
            others.iter().for_each(|t| put(mask, *t, false));
        } else {
            mask.fill(0);
            fit.iter().for_each(|t| put(mask, *t, true));
        }
    }
}

/// What tokens do where arguments stand between tags of one form.
#[derive(Debug)]
struct Between {
    /// In a bare text, from between two characters on. It has no end of its own, so none closes it.
    text: Inside,
    /// Those that have the whole tag in them that ends a value.
    whole: Vec<u32>,
    /// Those that end with a beginning of that tag, those with a last byte that the tag would swallow, and
    /// those that numbers and the words of JSON can have in them: each with the characters it needs as text,
    /// in this order.
    tails: Vec<(u32, u32)>,
    swallowed: Vec<(u32, u32)>,
    scalars: Vec<(u32, u32)>,
    /// A mask of those that can stand in a name which the schema does not declare.
    in_name: Vec<u64>,
    /// Those that end such a name: what follows it.
    after_name: Trie,
    /// The same tokens by what they have of the name.
    names: Vec<Content>,
    by_name: Vec<u32>,
    /// Those that go on to where another name can be.
    more_names: Vec<u32>,
}

impl Between {
    fn new(tags: Tags, index: &VocabMaskIndex) -> Between {
        let text = Inside::new(after_bare, PLAIN, index, index.all.all(), 0);
        let (tag, ends_name) = (tags.after_value(), tags.texts()[OPENED][0]);
        let whole = (0..index.tokens() as u32).filter(|t| contains(index.bytes(*t), tag)).collect();
        let (tails, swallowed, scalars, in_name) = (vec![], vec![], vec![], vec![0; index.words()]);
        let (after_name, names, by_name, more_names) = (Trie::default(), vec![], vec![], vec![]);
        let mut between = Between { text, whole, tails, swallowed, scalars, in_name, after_name, names, by_name, more_names };
        // What follows the name, the token, and what it has of the name.
        let mut ending: Vec<(&[u8], u32, &[u8])> = vec![];
        // From the shortest text on.
        for n in 0..between.text.need.len() - 1 {
            for i in between.text.need[n]..between.text.need[n + 1] {
                let token = between.text.by_need[i as usize];
                let (bytes, counted) = (index.bytes(token), (n as u32, token));
                if (1..tag.len()).any(|n| bytes.ends_with(&tag[..n])) {
                    between.tails.push(counted);
                }
                if bytes.last().is_some_and(|last| tags.swallows(*last)) {
                    between.swallowed.push(counted);
                }
                if bytes.iter().all(|b| b"-+.0123456789eE".contains(b)) || [&b"null"[..], b"true", b"false"].iter().any(|word| contains(word, bytes)) {
                    between.scalars.push(counted);
                }
                let is_plain = |b: &u8| *b >= 0x80 || tags.is_plain_in_name(*b as u32);
                match bytes.iter().position(|b| !is_plain(b)) {
                    None => put(&mut between.in_name, token, true),
                    Some(_) if contains(bytes, tag) => between.more_names.push(token),
                    Some(at) if bytes[at] == ends_name => ending.push((&bytes[at + 1..], token, &bytes[..at])),
                    Some(_) => {}
                }
            }
        }
        ending.sort_unstable();
        between.after_name = Trie::new(ending.iter().map(|(rest, token, _)| (*rest, *token)));
        ending.sort_by_key(|(_, _, name)| *name);
        for same in ending.chunk_by(|a, b| a.2 == b.2) {
            let from = between.by_name.len() as u32;
            between.by_name.extend(same.iter().map(|(_, token, _)| *token));
            between.names.push(Content { quote: same[0].2.len() as u32, tokens: (from, between.by_name.len() as u32) });
        }
        between
    }
}

/// Those of tokens with the characters they need that need so many.
fn needing(tokens: &[(u32, u32)], which: Range<u32>) -> impl Iterator<Item = u32> + '_ {
    let at = |n: u32| tokens.partition_point(|(need, _)| *need < n);
    tokens[at(which.start)..at(which.end)].iter().map(|(_, token)| *token)
}

/// Whether the bytes, after a string, contain another one.
fn closes_a_string(bytes: &[u8]) -> bool {
    let mut state = None;
    for b in bytes {
        state = match state {
            None if *b == b'"' => Some(PLAIN),
            None => None,
            Some(s) => match after(s, *b) {
                CLOSED => return true,
                BROKEN => return false,
                s => Some(s),
            },
        };
    }
    false
}

/// An index over a vocabulary, which finds the tokens that may follow a [`GrammarState`].
///
/// It does not depend on the grammar: one index serves all requests. It is made once per
/// vocabulary, and nothing it does afterwards allocates, but for what [`prepare`](Self::prepare) makes.
pub struct VocabMaskIndex {
    /// The bytes of all tokens, and where those of each begin.
    bytes: Vec<u8>,
    starts: Vec<u32>,
    longest: usize,
    all: Trie,
    /// The node per first byte, or [`NONE`].
    first: Vec<u32>,
    /// By state of the string automaton.
    inside: Vec<Inside>,
    openings: Vec<Inside>,
    /// By form of the tags. Most models have none.
    between: [OnceLock<Between>; Tags::ALL.len()],
}

/// Its size alone. Sessions have the index in them, and requests have sessions: whoever writes one of
/// them to a log does not mean the vocabulary.
impl fmt::Debug for VocabMaskIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VocabMaskIndex").field("tokens", &self.tokens()).finish_non_exhaustive()
    }
}

impl VocabMaskIndex {
    /// `vocab` has the bytes of every token, by its number. An empty one stands for a token that is
    /// not text, such as the end of the turn; it is never in a mask.
    ///
    /// # Panics
    /// If there are more than 2²⁶ tokens, or one of 64 KB.
    pub fn new(vocab: &[Vec<u8>]) -> VocabMaskIndex {
        assert!(vocab.len() <= 1 << TOKEN_BITS, "{} tokens", vocab.len());
        assert!(vocab.iter().all(|t| t.len() < 1 << 16), "a token of 64 KB");
        let mut index = VocabMaskIndex {
            bytes: vec![],
            starts: vec![0],
            longest: 0,
            all: Trie::default(),
            first: vec![NONE; 256],
            inside: vec![],
            openings: vec![],
            between: Default::default(),
        };
        for token in vocab {
            index.bytes.extend(token);
            index.starts.push(u32::try_from(index.bytes.len()).expect("less than 4 GB of tokens"));
            index.longest = index.longest.max(token.len());
        }
        let mut sorted: Vec<u32> = (0..vocab.len() as u32).filter(|t| !vocab[*t as usize].is_empty()).collect();
        sorted.sort_by_key(|t| &vocab[*t as usize]);
        index.all = Trie::new(sorted.iter().map(|t| (&vocab[*t as usize][..], *t)));
        index.inside = (0..STATES as u8).map(|state| Inside::new(after, state, &index, index.all.all(), 0)).collect();
        let mut at = 0;
        while at < index.all.all().end {
            index.first[index.all.nodes[at].byte as usize] = at as u32;
            at = index.all.nodes[at].skip as usize;
        }
        for at in index.all.all() {
            let below = index.all.below(at);
            if index.all.nodes[at].byte == b'"' && below.len() >= MANY {
                let opening = Inside::new(after, PLAIN, &index, below, index.all.nodes[at].depth as usize + 1);
                index.all.nodes[at].opens = index.openings.len() as u32;
                index.openings.push(opening);
            }
        }
        index
    }

    /// Makes what masks need for [arguments between tags](Grammar::tagged_arguments) of this form.
    /// Otherwise the first mask that needs it does, and takes as long.
    pub fn prepare(&self, tags: Tags) {
        self.between(tags);
    }

    fn between(&self, tags: Tags) -> &Between {
        self.between[tags as usize].get_or_init(|| Between::new(tags, self))
    }

    /// The number of tokens.
    pub fn tokens(&self) -> usize {
        self.starts.len() - 1
    }

    /// The words of a mask: bit `t % 64` of word `t / 64` is for token `t`.
    pub fn words(&self) -> usize {
        self.tokens().div_ceil(64)
    }

    /// The bytes of a token; none if there is no such token.
    #[inline]
    pub fn bytes(&self, token: u32) -> &[u8] {
        match self.starts.get(token as usize..token as usize + 2) {
            Some(at) => &self.bytes[at[0] as usize..at[1] as usize],
            None => &[],
        }
    }

    /// Makes a mask of the tokens that may follow.
    ///
    /// # Panics
    /// If the mask does not have [`words`](VocabMaskIndex::words) words.
    pub fn mask(&self, state: &mut GrammarState, mask: &mut [u64]) -> Allowed {
        let at = state.cursor;
        self.mask_at(state, at, mask)
    }

    /// The same for another cursor on the heap of the state.
    pub(crate) fn mask_at(&self, state: &mut GrammarState, at: Cursor, mask: &mut [u64]) -> Allowed {
        assert_eq!(mask.len(), self.words(), "words of a mask");
        let end = state.grammar.can_end(&mut state.heap, &at);
        state.path.clear();
        state.path.reserve(self.longest + 4);
        let grammar = &state.grammar;
        let mut on = Walk { grammar, heap: &mut state.heap, path: &mut state.path };
        match at.at {
            At::Ended => mask.fill(0),
            At::InString(text) | At::InName(text) if text.is_free() => self.text(&mut on, at, &text, &self.inside[text.chars.state as usize], mask),
            At::InTagName(text) if text.is_free() && text.chars.at_boundary() => self.tag_name(&mut on, at, &text, mask),
            At::Bare(bare) if bare.is_open() => self.bare(&mut on, at, &bare, mask),
            _ => {
                mask.fill(0);
                let base = on.heap.len();
                let from = grammar.gather(on.heap, at);
                grammar.candidates(&at.at, |b| {
                    let node = self.first[b as usize];
                    if node != NONE {
                        self.walk(&mut on, &self.all, node as usize..self.all.nodes[node as usize].skip as usize, from, 1, mask);
                    }
                    true
                });
                on.heap.truncate(base);
            }
        }
        if let Some(tagged) = grammar.tagged.as_ref().filter(|_| !grammar.never.is_empty()) {
            // The tables of JSON know nothing of a text that a string must not have in it.
            let mut check = |token: u32| put(mask, token, on.allows(at, self.bytes(token)));
            self.between(tagged.tags).whole.iter().for_each(|t| check(*t));
            if let At::InString(Text { never: begun @ 1.., .. }) | At::InName(Text { never: begun @ 1.., .. }) = at.at {
                self.all.along(&grammar.never[begun as usize..], check);
            }
        }
        Allowed { tokens: mask.iter().map(|w| w.count_ones() as usize).sum(), end }
    }

    /// The mask in the name of an argument in its tag, if it need not be a declared one.
    fn tag_name(&self, on: &mut Walk, at: Cursor, text: &Text, mask: &mut [u64]) {
        let Some(tagged) = &on.grammar.tagged else { return };
        let between = self.between(tagged.tags);
        mask.copy_from_slice(&between.in_name);
        between.more_names.iter().for_each(|t| put(mask, *t, on.allows(at, self.bytes(*t))));

        // Most names are like any other that is new to the state: what may follow them is found once for all.
        let (base, ends_name) = (on.heap.len(), tagged.tags.texts()[OPENED][0]);
        let close = |on: &mut Walk, text: Text| {
            let mut closed = Cursor { at: At::InTagName(text), ..at };
            on.grammar.step(on.heap, &mut closed, ends_name).then_some(closed)
        };
        if let Some(closed) = close(on, on.grammar.unknown(&at, text, 0)) {
            between.after_name.set_first(1, mask);
            if !between.after_name.all().is_empty() {
                self.walk(on, &between.after_name, between.after_name.all(), closed, 1, mask);
            }
        }
        on.heap.truncate(base);
        for name in &between.names {
            let tokens = &between.by_name[name.tokens.0 as usize..name.tokens.1 as usize];
            let end = name.quote as usize;
            let mut text = *text;
            for b in &self.bytes(tokens[0])[..end] {
                text.step_bare(*b, &on.grammar.strings);
            }
            if !on.grammar.is_known(on.heap, &at, &text) {
                continue;
            }
            let closed = close(on, text);
            for token in tokens {
                put(mask, *token, closed.is_some_and(|closed| on.allows(closed, &self.bytes(*token)[end + 1..])));
            }
            on.heap.truncate(base);
        }
        if text.node != NONE {
            // Of a declared name the tag may have more characters than of the others.
            let declared = Cursor { at: At::InTagName(Text { room: 0, ..*text }), ..at };
            self.walk_declared(on, self.all.all(), declared, mask);
        }
    }

    /// The mask in a value that stands bare, where any character may follow.
    fn bare(&self, on: &mut Walk, at: Cursor, bare: &Bare, mask: &mut [u64]) {
        let Some(tagged) = &on.grammar.tagged else { return };
        let (between, tag) = (self.between(tagged.tags), tagged.tags.after_value());
        let most = if bare.room == NONE { NONE } else { bare.room - 1 };
        between.text.stay(most, mask);

        // The tag may end within a token, and then the value has.
        let mut check = |token: u32| put(mask, token, on.allows(at, self.bytes(token)));
        between.whole.iter().for_each(|t| check(*t));
        self.all.along(&tag[bare.tag as usize..], &mut check);
        if most != NONE {
            // It may begin at the end of one that has more characters than the value; and a value of as many
            // as it may have must be one that can end there.
            needing(&between.tails, most + 1..NONE).for_each(&mut check);
            needing(&between.swallowed, most..most + 1).for_each(&mut check);
            if bare.may_be_json() {
                needing(&between.scalars, most..most + 1).for_each(&mut check);
            }
            // Declared strings, numbers and words may be longer than the others.
            let others = Cursor { at: At::Bare(bare.without_room()), ..at };
            self.walk_declared(on, self.all.all(), others, mask);
        }
        for bracket in b"{[".iter().copied().filter(|b| bare.opens(*b)) {
            let node = self.first[bracket as usize];
            if node != NONE {
                let nodes = node as usize..self.all.nodes[node as usize].skip as usize;
                let tokens = self.all.nodes[nodes.start].tokens as usize..self.all.nodes[nodes.end].tokens as usize;
                self.all.tokens[tokens].iter().for_each(|t| put(mask, *t, false));
                self.walk(on, &self.all, nodes, at, 1, mask);
            }
        }
    }

    /// Sets the bit of every token at `nodes` of a trie whose bytes, from the depth of the first
    /// node on, can follow `from`, if `sets` has the bit of its small number.
    fn walk(&self, on: &mut Walk, trie: &Trie, nodes: Range<usize>, from: Cursor, sets: u64, mask: &mut [u64]) {
        let (base, bottom) = (on.heap.len(), on.path.len());
        on.path.push((from, base as u32));
        let top = trie.nodes[nodes.start].depth as usize;
        let mut at = nodes.start;
        while at < nodes.end {
            let node = &trie.nodes[at];
            let place = bottom + node.depth as usize - top;
            let (mut cursor, len) = on.path[place];
            on.heap.truncate(len as usize);
            if !on.grammar.step(on.heap, &mut cursor, node.byte) {
                at = node.skip as usize;
                continue;
            }
            trie.set(at, at + 1, sets, mask);
            at += 1;
            if node.skip as usize > at {
                on.path.truncate(place + 1);
                if node.opens != NONE {
                    match cursor.at {
                        At::InString(text) | At::InName(text) if text.is_free() => {
                            self.text(on, cursor, &text, &self.openings[node.opens as usize], mask);
                            at = node.skip as usize;
                        }
                        _ => cursor = on.grammar.gather(on.heap, cursor),
                    }
                }
                on.path.push((cursor, on.heap.len() as u32));
            }
        }
        on.path.truncate(bottom);
        on.heap.truncate(base);
    }

    /// Sets the bits of the tokens at `nodes` that make one of the declared strings of a text, or its beginning.
    fn walk_declared(&self, on: &mut Walk, nodes: Range<usize>, from: Cursor, mask: &mut [u64]) {
        let base = on.heap.len();
        let from = on.grammar.gather(on.heap, from);
        self.walk(on, &self.all, nodes, from, 1, mask);
        on.heap.truncate(base);
    }

    /// The bits of the tokens `inside` a string or a name that need not be a declared one.
    fn text(&self, on: &mut Walk, at: Cursor, text: &Text, inside: &Inside, mask: &mut [u64]) {
        // How many characters may follow, and that as bits.
        let most = if text.room == NONE { NONE } else { text.room - 1 };
        let fitting = if most < 63 { (2 << most) - 1 } else { u64::MAX };
        inside.stay(most, mask);

        // Most strings are like any other of their length. Of the string as it is now more is known.
        let base = on.heap.len();
        let mut sets = [inside.lengths & fitting; 64];
        let mut len = 1;
        let known = on.grammar.known_ahead(on.heap, &at, text);
        if known & sets[0] & 1 != 0 && on.grammar.is_known(on.heap, &at, text) {
            sets[0] &= !1;
            self.close(on, at, text, inside, 1, mask);
        }
        on.grammar.split_by_length(on.heap, &at, text, &mut sets, &mut len);
        for set in sets[..len].iter().filter(|set| **set != 0) {
            self.close(on, at, &on.grammar.unknown(&at, text, set.trailing_zeros()), inside, *set, mask);
        }

        // The tokens for which that may be wrong, one by one.
        self.close_as_known(on, at, text, inside, known & inside.lengths & fitting & !1, mask);
        for token in &inside.long {
            put(mask, *token, on.allows(at, &self.bytes(*token)[inside.start..]));
        }
        if let At::InName(_) = at.at {
            // The second string may be a name of the same object, and the same as the first.
            for token in &inside.twice {
                if mask_has(mask, *token) {
                    put(mask, *token, on.allows(at, &self.bytes(*token)[inside.start..]));
                }
            }
        }
        debug_assert_eq!(on.heap.len(), base);
        if most != NONE && text.node != NONE {
            // A declared string may be longer than the others.
            let declared = Cursor { at: At::InString(Text { room: 0, ..*text }), ..at };
            self.walk_declared(on, inside.nodes.clone(), declared, mask);
        }
    }

    /// The bits of the tokens that close the string after so many characters, if it is then `text`.
    fn close(&self, on: &mut Walk, mut at: Cursor, text: &Text, inside: &Inside, sets: u64, mask: &mut [u64]) {
        let base = on.heap.len();
        if on.grammar.close_text(on.heap, &mut at, text) {
            inside.close.set_first(sets, mask);
            if !inside.close.all().is_empty() {
                self.walk(on, &inside.close, inside.close.all(), at, sets, mask);
            }
        }
        on.heap.truncate(base);
    }

    /// Corrects the bits of the tokens that close the text after as many characters as `lengths` has bits for,
    /// where these make it one that the grammar knows. Many tokens have the same bytes before the quote.
    fn close_as_known(&self, on: &mut Walk, at: Cursor, text: &Text, inside: &Inside, lengths: u64, mask: &mut [u64]) {
        let contents = |n: usize| &inside.contents[inside.before[n] as usize..inside.before[n + 1] as usize];
        let contents = (0..=MOST_BEFORE).filter(|n| lengths >> n & 1 != 0).flat_map(contents);
        let bottom = on.heap.len();
        // An object may have thousands of names. To sort them takes as long as to look for a few texts in them.
        let sorted = contents.clone().nth(UNSORTED).is_some();
        if sorted {
            on.grammar.sort_names(on.heap, &at);
        }
        let (names, base) = (bottom..on.heap.len(), on.heap.len());
        for content in contents {
            let tokens = &inside.by_content[content.tokens.0 as usize..content.tokens.1 as usize];
            let quote = content.quote as usize;
            let mut text = *text;
            for b in &self.bytes(tokens[0])[inside.start..quote] {
                text.step(*b, &on.grammar.strings);
            }
            let known = if sorted { on.grammar.may_be_known(&text, &on.heap[names.clone()]) } else { on.grammar.is_known(on.heap, &at, &text) };
            if !known {
                continue;
            }
            let mut closed = at;
            let closes = on.grammar.close_text(on.heap, &mut closed, &text);
            for token in tokens {
                put(mask, *token, closes && on.allows(closed, &self.bytes(*token)[quote + 1..]));
            }
            on.heap.truncate(base);
        }
        on.heap.truncate(bottom);
    }

    /// Writes the text that must follow as tokens, each the longest that fits, and returns how
    /// many. They are drafts: the text is certain and how a model cuts it into tokens is not.
    ///
    /// Of this text it looks at 256 bytes at most, and at none that the drafts do not need.
    pub fn fast_forward(&self, state: &mut GrammarState, drafts: &mut [u32]) -> usize {
        state.read_forced(|bytes| {
            // Where a longer token might have come, the next one begins with bytes that were read.
            let (mut text, mut len) = ([0; 256], 0);
            let byte = |i: usize| {
                if i == len {
                    let next = text.get_mut(i)?;
                    *next = bytes.next()?;
                    len += 1;
                }
                Some(text[i])
            };
            self.cut_as_read(byte, drafts)
        })
    }

    /// Cuts a text into tokens, each the longest that fits, as far as there is room for them and
    /// there are such tokens. Returns how many.
    pub(crate) fn cut(&self, text: &[u8], drafts: &mut [u32]) -> usize {
        self.cut_as_read(|i| text.get(i).copied(), drafts)
    }

    /// The same for a text of which `byte` gives the byte at a place. It is asked for one place after the
    /// other, for some of them again, and for none that no token could reach.
    fn cut_as_read(&self, mut byte: impl FnMut(usize) -> Option<u8>, drafts: &mut [u32]) -> usize {
        let (mut n, mut from) = (0, 0);
        while n < drafts.len() {
            let mut longest = None;
            self.all.beginnings((from..).map_while(&mut byte), |tokens, bytes| longest = Some((tokens[0], bytes)));
            let Some((token, bytes)) = longest else { break };
            drafts[n] = token;
            from += bytes;
            n += 1;
        }
        n
    }

    /// Makes a mask of every token there is.
    pub(crate) fn allow_all(&self, mask: &mut [u64]) {
        mask.fill(u64::MAX);
        if let (Some(last), rest @ 1..) = (mask.last_mut(), self.tokens() % 64) {
            *last = (1 << rest) - 1;
        }
    }

    /// Adds the tokens that a text begins with to a mask.
    pub(crate) fn allow_beginnings(&self, text: &[u8], mask: &mut [u64]) {
        self.all.beginnings(text.iter().copied(), |tokens, _| tokens.iter().for_each(|t| put(mask, *t, true)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every byte of a text that is certain takes a look at all alternatives of a schema.
    #[test]
    fn a_text_is_read_no_further_than_a_token_could_go() {
        let index = VocabMaskIndex::new(&["a", "ab", "abcde", "x"].map(|t| t.as_bytes().to_vec()));
        let cut = |text: &str, room: usize| {
            let (mut drafts, mut read) = (vec![0; room], 0);
            let byte = |i: usize| {
                assert!(i <= read, "one after the other");
                read = read.max(i + 1);
                text.as_bytes().get(i).copied()
            };
            let n = index.cut_as_read(byte, &mut drafts);
            assert_eq!(index.cut(text.as_bytes(), &mut vec![0; room]), n);
            (drafts[..n].to_vec(), read)
        };
        assert_eq!(cut("xxx", 0), (vec![], 0), "nothing without room");
        // Behind `x` there is no longer token, and behind `ab` there is one up to the `d` that does not come.
        assert_eq!(cut("xxx", 1), (vec![3], 1));
        assert_eq!(cut("abcabc", 1), (vec![1], 4));
        assert_eq!(cut("abcdeabcde", 1), (vec![2], 5));
        assert_eq!(cut("xabx", 3), (vec![3, 1, 3], 4));
        // No token begins with `c`, and the text is over.
        assert_eq!(cut("abcabc", 5), (vec![1], 4));
        assert_eq!(cut("xab", 5), (vec![3, 1], 4));
    }
}

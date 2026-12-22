//! Which tokens may follow: a mask over the vocabulary.
//!
//! The vocabulary is a trie, and a walk of it asks the automaton once per byte that tokens share.
//! Between strings that is quick, because JSON allows few bytes there and a refused byte cuts off
//! everything below it. Inside a string it is not: nearly the whole vocabulary may follow. But
//! there the answer hardly depends on the grammar. A token without the closing quote stays inside
//! the string, which one of a few masks says that were made with the index. The tokens with a
//! closing quote are few. What decides about them is what follows the quote, so they make a small
//! trie of those rests, which is walked from the state after the string.
use crate::automaton::{At, Cursor, Text};
use crate::grammar::Grammar;
use crate::state::GrammarState;
use crate::text::{after, BROKEN, CLOSED, PLAIN, STATES};
use crate::NONE;

/// Bits of a token number. The others hold the characters before a closing quote.
const TOKEN_BITS: u32 = 26;
/// Tokens with more characters before the quote are looked at one by one.
const MOST_BEFORE: usize = 62;
/// Masks by number of characters are made until no more tokens than this need more.
const FEW: usize = 512;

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

/// The tokens of a mask, ascending.
pub fn mask_tokens(mask: &[u64]) -> impl Iterator<Item = u32> + '_ {
    mask.iter().enumerate().flat_map(|(i, word)| {
        let rest = |w: &u64| Some(w & (w - 1)).filter(|w| *w != 0);
        std::iter::successors(Some(*word).filter(|w| *w != 0), rest).map(move |w| i as u32 * 64 + w.trailing_zeros())
    })
}

fn put(mask: &mut [u64], token: u32, allowed: bool) {
    let bit = 1 << (token % 64);
    let word = &mut mask[token as usize / 64];
    *word = if allowed { *word | bit } else { *word & !bit };
}

#[derive(Debug, Clone, Copy)]
struct Node {
    /// The node after the last one below this one.
    skip: u32,
    /// Where the tokens that end here begin; they end where those of the next node begin.
    tokens: u32,
    depth: u32,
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
        let node = |trie: &Trie, depth: usize, byte: u8| Node { skip: 0, tokens: trie.tokens.len() as u32, depth: depth as u32, byte };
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

    /// Sets the bit of every token whose bytes can follow `from`, if `sets` has the bit of its
    /// small number.
    fn walk(&self, on: &mut Walk, from: Cursor, sets: u64, mask: &mut [u64]) {
        let set = |of: std::ops::Range<u32>, mask: &mut [u64]| {
            for t in &self.tokens[of.start as usize..of.end as usize] {
                let token = t & ((1 << TOKEN_BITS) - 1);
                mask[token as usize / 64] |= (sets >> (t >> TOKEN_BITS) & 1) << (token % 64);
            }
        };
        set(0..self.nodes[0].tokens, mask);
        let base = on.heap.len();
        on.path.clear();
        on.path.push((from, base as u32));
        let mut at = 0;
        while at + 1 < self.nodes.len() {
            let node = &self.nodes[at];
            let (mut cursor, len) = on.path[node.depth as usize];
            on.heap.truncate(len as usize);
            if !on.grammar.step(on.heap, &mut cursor, node.byte) {
                at = node.skip as usize;
                continue;
            }
            at += 1;
            set(node.tokens..self.nodes[at].tokens, mask);
            if node.skip as usize > at {
                on.path.truncate(node.depth as usize + 1);
                on.path.push((cursor, on.heap.len() as u32));
            }
        }
        on.heap.truncate(base);
    }

    /// The first of the tokens with the most bytes that `bytes` begins with, and their number.
    fn longest(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        let mut longest = None;
        let (mut at, mut end) = (0, self.nodes.len() - 1);
        for (depth, b) in bytes.iter().enumerate() {
            while at < end && self.nodes[at].byte != *b {
                at = self.nodes[at].skip as usize;
            }
            if at >= end {
                break;
            }
            let tokens = self.nodes[at].tokens;
            end = self.nodes[at].skip as usize;
            at += 1;
            if tokens < self.nodes[at].tokens {
                longest = Some((self.tokens[tokens as usize], depth + 1));
            }
        }
        longest
    }
}

/// What a walk needs of a state.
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
    /// Where the quote is.
    quote: u32,
    /// The tokens, in the list of the owner.
    tokens: (u32, u32),
}

/// What the tokens do after one state of the string automaton.
#[derive(Debug, Default)]
struct Inside {
    /// Those that stay inside the string.
    stay: Vec<u64>,
    /// The same as a list, by the number of characters they need: those they complete, and one
    /// more if they end in the middle of one. The ones that need n start at `need[n]`.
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
    fn new(state: u8, index: &VocabMaskIndex, sorted: &[u32]) -> Inside {
        let mut inside = Inside { stay: vec![0; index.words()], ..Inside::default() };
        let mut staying: Vec<(u32, u32)> = vec![];
        // What follows the quote, the token, the characters before the quote and its place.
        let mut closing: Vec<(&[u8], u32, u32, usize)> = vec![];
        for token in sorted {
            let bytes = index.bytes(*token);
            let (mut at, mut chars) = (state, 0);
            for (i, b) in bytes.iter().enumerate() {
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
                put(&mut inside.stay, *token, true);
                staying.push((chars + (at != PLAIN) as u32, *token));
            }
        }
        staying.sort_unstable();
        let most = staying.last().map_or(0, |(need, _)| *need);
        inside.need = (0..=most + 1).map(|n| staying.partition_point(|(need, _)| *need < n) as u32).collect();
        inside.by_need = staying.iter().map(|(_, token)| *token).collect();
        if state == PLAIN {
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
        let content = |c: &(&[u8], u32, u32, usize)| &index.bytes(c.1)[..c.3];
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

    /// Makes a mask of the tokens that stay inside the string and need at most so many characters.
    fn stay(&self, characters: u32, mask: &mut [u64]) {
        let n = characters as usize;
        if n + 1 >= self.need.len() {
            mask.copy_from_slice(&self.stay);
        } else if let Some(at_most) = self.at_most.get(n) {
            mask.copy_from_slice(at_most);
        } else {
            let (fit, others) = self.by_need.split_at(self.need[n + 1] as usize);
            if others.len() < fit.len() {
                mask.copy_from_slice(&self.stay);
                others.iter().for_each(|t| put(mask, *t, false));
            } else {
                mask.fill(0);
                fit.iter().for_each(|t| put(mask, *t, true));
            }
        }
    }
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
/// vocabulary, and nothing it does afterwards allocates.
#[derive(Debug)]
pub struct VocabMaskIndex {
    /// The bytes of all tokens, and where those of each begin.
    bytes: Vec<u8>,
    starts: Vec<u32>,
    longest: usize,
    all: Trie,
    /// By state of the string automaton.
    inside: Vec<Inside>,
}

impl VocabMaskIndex {
    /// `vocab` has the bytes of every token, by its number. An empty one stands for a token that is
    /// not text, such as the end of the turn; it is never in a mask.
    ///
    /// # Panics
    /// If there are more than 2²⁶ tokens.
    pub fn new(vocab: &[Vec<u8>]) -> VocabMaskIndex {
        assert!(vocab.len() <= 1 << TOKEN_BITS, "{} tokens", vocab.len());
        let mut index = VocabMaskIndex { bytes: vec![], starts: vec![0], longest: 0, all: Trie::default(), inside: vec![] };
        for token in vocab {
            index.bytes.extend(token);
            index.starts.push(u32::try_from(index.bytes.len()).expect("less than 4 GB of tokens"));
            index.longest = index.longest.max(token.len());
        }
        let mut sorted: Vec<u32> = (0..vocab.len() as u32).filter(|t| !vocab[*t as usize].is_empty()).collect();
        sorted.sort_by_key(|t| &vocab[*t as usize]);
        index.all = Trie::new(sorted.iter().map(|t| (&vocab[*t as usize][..], *t)));
        index.inside = (0..STATES as u8).map(|state| Inside::new(state, &index, &sorted)).collect();
        index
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
        state.path.reserve(self.longest + 1);
        let mut on = Walk { grammar: &state.grammar, heap: &mut state.heap, path: &mut state.path };
        match at.at {
            At::Ended => mask.fill(0),
            At::InString(text) | At::InName(text) if text.is_free() => self.text(&mut on, at, &text, mask),
            _ => {
                mask.fill(0);
                self.all.walk(&mut on, at, 1, mask);
            }
        }
        Allowed { tokens: mask.iter().map(|w| w.count_ones() as usize).sum(), end }
    }

    /// The mask inside a string or a name that need not be a declared one.
    fn text(&self, on: &mut Walk, at: Cursor, text: &Text, mask: &mut [u64]) {
        let inside = &self.inside[text.chars.state as usize];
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
            let mut closed = at;
            if on.grammar.close_text(on.heap, &mut closed, text) {
                inside.close.walk(on, closed, 1, mask);
            }
            on.heap.truncate(base);
        }
        on.grammar.split_by_length(on.heap, &at, text, &mut sets, &mut len);
        for set in sets[..len].iter().filter(|set| **set != 0) {
            let mut closed = at;
            if on.grammar.close_text(on.heap, &mut closed, &on.grammar.unknown(&at, text, set.trailing_zeros())) {
                inside.close.walk(on, closed, *set, mask);
            }
            on.heap.truncate(base);
        }

        // The tokens for which that may be wrong, one by one.
        let mut known = known & inside.lengths & fitting & !1;
        while known != 0 {
            let n = known.trailing_zeros() as usize;
            known &= known - 1;
            for content in &inside.contents[inside.before[n] as usize..inside.before[n + 1] as usize] {
                self.close_as_known(on, at, text, &inside.by_content[content.tokens.0 as usize..content.tokens.1 as usize], content.quote as usize, mask);
            }
        }
        for token in &inside.long {
            put(mask, *token, on.allows(at, self.bytes(*token)));
        }
        if let At::InName(_) = at.at {
            // The second string may be a name of the same object, and the same as the first.
            for token in &inside.twice {
                if mask_has(mask, *token) {
                    put(mask, *token, on.allows(at, self.bytes(*token)));
                }
            }
        }
        if most != NONE && text.node != NONE {
            // A declared string may be longer than the others.
            let declared = Text { room: 0, ..*text };
            self.all.walk(on, Cursor { at: At::InString(declared), ..at }, 1, mask);
        }
    }

    /// Corrects the bits of tokens that have the same bytes before a closing quote, if these make
    /// the text one that the grammar knows.
    fn close_as_known(&self, on: &mut Walk, at: Cursor, text: &Text, tokens: &[u32], quote: usize, mask: &mut [u64]) {
        let mut text = *text;
        for b in &self.bytes(tokens[0])[..quote] {
            text.step(*b, &on.grammar.strings);
        }
        if !on.grammar.is_known(on.heap, &at, &text) {
            return;
        }
        let (base, mut closed) = (on.heap.len(), at);
        let closes = on.grammar.close_text(on.heap, &mut closed, &text);
        for token in tokens {
            put(mask, *token, closes && on.allows(closed, &self.bytes(*token)[quote + 1..]));
        }
        on.heap.truncate(base);
    }

    /// Writes the text that must follow as tokens, each the longest that fits, and returns how
    /// many. They are drafts: the text is certain and how a model cuts it into tokens is not.
    pub fn fast_forward(&self, state: &mut GrammarState, drafts: &mut [u32]) -> usize {
        let mut forced = [0; 256];
        let len = state.forced(&mut forced);
        let mut rest = &forced[..len];
        let mut n = 0;
        while n < drafts.len() {
            let Some((token, bytes)) = self.all.longest(rest) else { break };
            drafts[n] = token;
            rest = &rest[bytes..];
            n += 1;
        }
        n
    }
}

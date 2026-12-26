//! The byte-level BPE tokenizer over `META_TOKTAB`: regex split, then merges by rank (tiktoken's
//! rule). It runs Tekken, whose regular ids follow the special ones, and what a Hugging Face
//! `tokenizer.json` describes, whose regular ids come first ([`IdLayout`]).
//!
//! The ids are tiktoken's for every text tiktoken encodes (T-TOK, `tests/golden/ttok/`), and those
//! of Hugging Face's `tokenizers` (`tests/tokenizer_json.rs`). Two things are done differently, so
//! that a prompt costs time in proportion to its length whatever it is made of:
//!
//! - for a piece of [`LARGE_PIECE`] bytes or more, equal pairs in a run of one byte can merge
//!   together. Otherwise a heap does the merges in O(n log n), where the scan of
//!   tiktoken's small-piece routine is O(n²) (a megabyte of letters without a space: minutes);
//! - the split patterns of the models this engine knows ([`KNOWN`]) are not given to the backtracking
//!   regex engine ([`Split`]). That engine walks every loop of a pattern with one stack entry per
//!   character and gives up beyond a million (tiktoken fails the same way on a million spaces:
//!   "Regex error while tokenizing"), and the look-ahead of Tekken's pattern over a run of digits
//!   makes a run of n digits cost O(n²), for tiktoken too. The same pieces come out of three automata
//!   and two rules.
//!
//! Any other pattern goes to the regex engine as before.
use std::cmp::Reverse;
use std::collections::hash_map::RandomState;
use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasher;
use std::sync::Arc;

use sparkplug_core::tokenizer::{StreamDecoder, Tokenizer, Utf8Accumulator};
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::TokenId;

#[cfg(doc)]
use crate::toktab::IdLayout;
use crate::toktab::TokTab;
use crate::FormatError;

/// How a pattern cuts a run of numerals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numerals {
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`: as many numerals, at most three, as leave
    /// a multiple of three before the end of the run. A run of `count` is therefore cut into
    /// `(count − 1) mod 3 + 1` of them, then threes, and the second alternative never gets to match.
    ThreesFromTheEnd,
    /// `\p{N}{1,n}`: groups of `n` from the start, then what is left.
    FromTheStart(usize),
}

/// A split pattern that [`Split`] applies by itself: seven alternatives, or eight, tried in the
/// order they are written in at every position.
struct Known {
    pattern: &'static str,
    /// The alternatives that neither match a numeral nor look ahead, in the same order, anchored: a
    /// word with what leads it (two of them), punctuation with what trails it, whitespace up to its
    /// last line end.
    plain: &'static str,
    numerals: Numerals,
    ascii: Ascii,
}

/// Where the patterns differ in what they do with ASCII ([`Split::ascii_piece`]).
#[derive(Debug, Clone, Copy)]
struct Ascii {
    /// A word is upper-case letters, then lower-case ones: `helloWorld` is two.
    cased: bool,
    /// `'s` and its like belong to the word before them, or are a piece of their own.
    contractions: bool,
    /// A slash goes with the line ends after punctuation.
    slashes: bool,
}

macro_rules! known {
    ($numerals:expr, $ascii:expr, $first:literal, $second:literal, $number:literal, $punctuation:literal, $line_end:literal) => {
        Known {
            pattern: concat!($first, "|", $second, "|", $number, "|", $punctuation, "|", $line_end, r"|\s+(?!\S)|\s+"),
            plain: concat!(r"\A(?:", $first, "|", $second, "|", $punctuation, "|", $line_end, ")"),
            numerals: $numerals,
            ascii: $ascii,
        }
    };
}

const TEKKEN: Known = known!(
    Numerals::ThreesFromTheEnd,
    Ascii { cased: true, contractions: false, slashes: true },
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+"
);

const MUSE_GLIMMER: Known = known!(
    Numerals::FromTheStart(3),
    Ascii { cased: true, contractions: true, slashes: true },
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+"
);

const QWEN4: Known = known!(
    Numerals::FromTheStart(1),
    Ascii { cased: false, contractions: true, slashes: false },
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"\p{N}",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"\s*[\r\n]+"
);

const KNOWN: [Known; 3] = [TEKKEN, MUSE_GLIMMER, QWEN4];

/// The split pattern of Tekken v15 (`config.pattern` of the model's `tekken.json`).
pub const TEKKEN_PATTERN: &str = TEKKEN.pattern;
/// The split pattern of Muse-Glimmer-1.5-30B's `tokenizer.json`.
pub const MUSE_GLIMMER_PATTERN: &str = MUSE_GLIMMER.pattern;
/// The split pattern of Qwen4-35B-A3B, in its `tokenizer.json` and in its own code.
pub const QWEN4_PATTERN: &str = QWEN4.pattern;

/// From this many bytes on, a piece is merged with a heap rather than by scanning.
pub const LARGE_PIECE: usize = 256;

/// What a byte is to the patterns: a bit for each kind.
const KINDS: [u8; 256] = {
    let mut kinds = [OTHER; 256];
    let mut b = 0;
    while b < 256 {
        kinds[b] = match b as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => DIGIT,
            b'\r' | b'\n' => LINE_END,
            b' ' | b'\t' | 0x0B | 0x0C => BLANK,
            0x80.. => BEYOND,
            _ => OTHER,
        };
        b += 1;
    }
    kinds
};
const LOWER: u8 = 1;
const UPPER: u8 = 2;
const DIGIT: u8 = 4;
const LINE_END: u8 = 8;
const BLANK: u8 = 16;
/// Punctuation, symbols and control characters.
const OTHER: u8 = 32;
/// A byte of a character that is not ASCII.
const BEYOND: u8 = 64;

/// The piece at the start of a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// This many bytes, merged as one piece.
    Text(usize),
    /// A run of numerals of this many bytes, to be cut in groups ([`Tekken::numerals`]).
    Numerals(usize),
}

/// A [`Known`] pattern without backtracking. The alternatives that look ahead, and those for
/// numerals, are the ones that need care, and what they match can be said directly:
///
/// - the numerals' match only at a numeral, where no other alternative can start, and no other
///   alternative ends inside a run of numerals: a run is cut by the pattern's own rule
///   ([`Numerals`]);
/// - `\s+(?!\S)` and `\s+` are reached only on whitespace that neither leads a word or
///   punctuation nor contains a line end. The first then takes the run without its last character,
///   which the next piece starts with, or the whole run at the end of the text; the second takes a
///   run of one character.
///
/// The other four alternatives have no look-around: an automaton finds the match the
/// backtracking engine would, the first alternative that matches, each loop as long as it can be.
struct Split {
    plain: fancy_regex::Regex,
    /// `\A\p{N}+`
    run: fancy_regex::Regex,
    /// `\A\s+`
    spaces: fancy_regex::Regex,
    numerals: Numerals,
    ascii: Ascii,
}

impl Split {
    /// The split of `pattern`, if it is one of the [`KNOWN`] ones.
    fn of(pattern: &str) -> Option<Split> {
        let known = KNOWN.into_iter().find(|k| k.pattern == pattern)?;
        let automaton = |p: &str| fancy_regex::Regex::new(p).expect("a constant pattern");
        let (plain, run, spaces) = (automaton(known.plain), automaton(r"\A\p{N}+"), automaton(r"\A\s+"));
        Some(Split { plain, run, spaces, numerals: known.numerals, ascii: known.ascii })
    }

    /// The piece that `rest`, which is not empty, starts with.
    fn piece(&self, rest: &str) -> Piece {
        self.ascii_piece(rest.as_bytes()).unwrap_or_else(|| self.automatic_piece(rest))
    }

    /// The piece at the start of a text, if ASCII decides it. `None` where another character follows that may belong to
    /// the piece, and at an apostrophe if the pattern knows contractions: those are left to the automata.
    ///
    /// The alternatives in their order. Of ASCII, only letters and numerals are in `\p{L}`, `\p{M}` and `\p{N}`.
    fn ascii_piece(&self, rest: &[u8]) -> Option<Piece> {
        let kind = |i: usize| rest.get(i).map_or(0, |b| KINDS[*b as usize]);
        // Where the bytes of these kinds end that begin at `i`.
        let run = |mut i: usize, kinds: u8| {
            while kind(i) & kinds != 0 {
                i += 1;
            }
            i
        };
        let contraction = |i: usize| self.ascii.contractions && rest.get(i) == Some(&b'\'');
        if contraction(0) {
            return None;
        }
        // A word, with any character in front of it that is no letter, no numeral and no line end.
        let from = usize::from(kind(0) & (BLANK | OTHER) != 0);
        let end = if self.ascii.cased { run(run(from, UPPER), LOWER) } else { run(from, UPPER | LOWER) };
        if kind(end) == BEYOND {
            return None;
        }
        if end > from {
            return if contraction(end) { None } else { Some(Piece::Text(end)) };
        }
        if kind(0) == DIGIT {
            let end = run(0, DIGIT);
            return if kind(end) == BEYOND { None } else { Some(Piece::Numerals(end)) };
        }
        // Punctuation, with a space in front of it and the line ends behind it.
        let from = usize::from(rest.first() == Some(&b' '));
        let end = run(from, OTHER);
        if end > from {
            let behind = |b: &u8| matches!(b, b'\r' | b'\n') || (*b == b'/' && self.ascii.slashes);
            let tail = rest[end..].iter().take_while(|b| behind(b)).count();
            return if kind(end) == BEYOND { None } else { Some(Piece::Text(end + tail)) };
        }
        // Whitespace up to its last line end. Without one: all but the last character, which leads what follows.
        let end = run(0, BLANK | LINE_END);
        if end == 0 || kind(end) == BEYOND {
            return None;
        }
        let last_line_end = rest[..end].iter().rposition(|b| matches!(b, b'\r' | b'\n'));
        Some(Piece::Text(match last_line_end {
            Some(at) => at + 1,
            None if end == rest.len() => end,
            None => (end - 1).max(1),
        }))
    }

    /// [`Split::piece`] of any text.
    fn automatic_piece(&self, rest: &str) -> Piece {
        let at_start = |re: &fancy_regex::Regex| re.find(rest).ok().flatten().map(|m| m.end()).filter(|end| *end > 0);
        if let Some(end) = at_start(&self.plain) {
            return Piece::Text(end);
        }
        if let Some(end) = at_start(&self.run) {
            return Piece::Numerals(end);
        }
        match at_start(&self.spaces) {
            Some(end) if end == rest.len() => Piece::Text(end),
            Some(end) => {
                let last = rest[..end].chars().next_back().map_or(0, char::len_utf8);
                Piece::Text(if end > last { end - last } else { end })
            }
            // Not reached: a character is a letter, a mark, a numeral, whitespace or none of these, and
            // each case matched above. One character at a time would still lose no text.
            None => Piece::Text(rest.chars().next().map_or(rest.len(), char::len_utf8)),
        }
    }
}

/// The parts of a piece while it is merged. The memory is kept from one piece to the next.
#[derive(Default)]
pub(crate) struct Parts {
    bounds: Vec<usize>,
    ranks: Vec<u32>,
}

/// Merges the bytes of `piece`: always the pair of neighbours that joins to the token of the lowest
/// rank, the leftmost of equals (tiktoken's `_byte_pair_merge`), until no pair joins or only `parts`
/// parts are left. Returns the parts' boundaries, 0 and the piece's length among them.
pub(crate) fn merge<'a>(piece: &[u8], rank: impl Fn(&[u8]) -> Option<u32>, parts: usize, memory: &'a mut Parts) -> &'a [usize] {
    let Parts { bounds, ranks } = memory;
    bounds.clear();
    bounds.extend(0..=piece.len());
    // The rank of the pair of parts that starts at boundary `i`.
    let pair = |b: &[usize], i: usize| if i + 2 < b.len() { rank(&piece[b[i]..b[i + 2]]).unwrap_or(u32::MAX) } else { u32::MAX };
    ranks.clear();
    ranks.extend((0..bounds.len()).map(|i| pair(bounds, i)));
    while bounds.len() > parts + 1 {
        let (mut best, mut at) = (u32::MAX, usize::MAX);
        for (i, &r) in ranks.iter().enumerate().take(bounds.len().saturating_sub(2)) {
            if r < best {
                (best, at) = (r, i);
            }
        }
        if best == u32::MAX {
            break;
        }
        bounds.remove(at + 1);
        ranks.remove(at + 1);
        ranks[at] = pair(bounds, at);
        if at > 0 {
            ranks[at - 1] = pair(bounds, at - 1);
        }
    }
    bounds
}

/// The ranks of a table's tokens by their bytes, which stay where they are, in the table.
struct Ranks {
    /// By a byte, and by two bytes: [`Ranks::NONE`] where they are no token. Most questions are about two bytes.
    bytes: Vec<u32>,
    pairs: Vec<u32>,
    /// The rest, by hash: the upper half of the hash and the rank. An empty slot, where a search ends, has no rank.
    /// At least half of them are empty.
    slots: Vec<(u32, u32)>,
    /// What the hashes of this table begin with. No file can be made so that its tokens meet in one place.
    seed: u64,
}

impl Ranks {
    const NONE: u32 = u32::MAX;

    /// Of tokens that are the same, the first counts.
    fn of(tab: &TokTab) -> Ranks {
        let slots = (2 * tab.n_regular() as usize + 1).next_power_of_two();
        let seed = RandomState::new().hash_one(slots);
        let mut r = Ranks { bytes: vec![Ranks::NONE; 1 << 8], pairs: vec![Ranks::NONE; 1 << 16], slots: vec![(0, Ranks::NONE); slots], seed };
        for rank in 0..tab.n_regular() {
            let token = tab.token(rank);
            let at = match *token {
                [a] => &mut r.bytes[a as usize],
                [a, b] => &mut r.pairs[usize::from(a) << 8 | usize::from(b)],
                _ => {
                    let (hash, slot) = r.search(tab, token);
                    r.slots[slot].0 = hash;
                    &mut r.slots[slot].1
                }
            };
            if *at == Ranks::NONE {
                *at = rank;
            }
        }
        r
    }

    /// The hash of a token as its slot has it, and that slot, or the empty one that says there is none.
    fn search(&self, tab: &TokTab, token: &[u8]) -> (u32, usize) {
        let h = hash(self.seed, token);
        let (tag, last) = ((h >> 32) as u32, self.slots.len() - 1);
        let mut at = h as usize & last;
        loop {
            let (t, rank) = self.slots[at];
            if rank == Ranks::NONE || (t == tag && tab.token(rank) == token) {
                return (tag, at);
            }
            at = (at + 1) & last;
        }
    }

    fn get(&self, tab: &TokTab, token: &[u8]) -> Option<u32> {
        let rank = match *token {
            [a] => self.bytes[a as usize],
            [a, b] => self.pairs[usize::from(a) << 8 | usize::from(b)],
            _ => self.slots[self.search(tab, token).1].1,
        };
        (rank != Ranks::NONE).then_some(rank)
    }
}

fn fold(h: u64, word: u64) -> u64 {
    let p = u128::from(h ^ word) * 0x9E37_79B9_7F4A_7C15;
    p as u64 ^ (p >> 64) as u64
}

/// A hash of the length and of all bytes.
fn hash(seed: u64, b: &[u8]) -> u64 {
    let word = |b: &[u8], at: usize| u64::from(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()));
    let (mut h, mut rest) = (seed ^ b.len() as u64, b);
    while let Some((eight, more)) = rest.split_first_chunk::<8>() {
        (h, rest) = (fold(h, u64::from_le_bytes(*eight)), more);
    }
    let last = match rest.len() {
        0 => 0,
        n @ 1..=3 => u64::from(rest[0]) | u64::from(rest[n / 2]) << 8 | u64::from(rest[n - 1]) << 16,
        n => word(rest, 0) | word(rest, n - 4) << 32,
    };
    fold(h, last)
}

/// What cuts a text into pieces.
enum Splitter {
    /// For the [`KNOWN`] patterns.
    Automata(Box<Split>),
    /// For any other.
    Engine(fancy_regex::Regex),
}

struct Inner {
    tab: TokTab,
    /// The id of rank 0.
    first: u32,
    ranks: Ranks,
    split: Splitter,
    specials: HashMap<String, u32>,
    /// By id, the special tokens that decode to their text.
    texts: HashMap<u32, String>,
}

impl Inner {
    fn rank(&self, token: &[u8]) -> Option<u32> {
        self.ranks.get(&self.tab, token)
    }

    /// The bytes a token stands for; `None` for a control token and for an id without a token.
    fn bytes(&self, id: TokenId) -> Option<&[u8]> {
        match id.checked_sub(self.first) {
            Some(rank) if rank < self.tab.n_regular() => Some(self.tab.token(rank)),
            _ => self.texts.get(&id).map(|t| t.as_bytes()),
        }
    }
}

fn engine(pattern: &str) -> Result<fancy_regex::Regex, FormatError> {
    fancy_regex::Regex::new(pattern).map_err(|e| FormatError::Invalid(format!("tokenizer pattern: {e}")))
}

/// The tokenizer of an artifact. (Named after the first it ran.)
#[derive(Clone)]
pub struct Tekken {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Tekken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tekken").field("n_regular", &self.inner.tab.n_regular()).field("n_special", &self.inner.tab.n_special()).finish()
    }
}

impl Tekken {
    pub fn from_toktab(tab: TokTab) -> Result<Tekken, FormatError> {
        let split = match Split::of(&tab.pattern) {
            Some(split) => Splitter::Automata(Box::new(split)),
            None => Splitter::Engine(engine(&tab.pattern)?),
        };
        let ranks = Ranks::of(&tab);
        if let Some(b) = ranks.bytes.iter().position(|r| *r == Ranks::NONE) {
            return Err(FormatError::Invalid(format!("tokenizer has no token for byte {b:#04x}")));
        }
        // More than the index of the tokens for structured output has bits for (`VocabMaskIndex`).
        if tab.max_token_bytes() > u16::MAX.into() {
            return Err(FormatError::Invalid(format!("tokenizer has a token of {} bytes (at most {})", tab.max_token_bytes(), u16::MAX)));
        }
        let specials = tab.specials.iter().map(|s| (s.text.clone(), s.id)).collect();
        let texts = tab.specials.iter().filter(|s| s.is_text).map(|s| (s.id, s.text.clone())).collect();
        Ok(Tekken { inner: Arc::new(Inner { first: tab.first_regular(), tab, ranks, split, specials, texts }) })
    }

    /// The same tokenizer with the pattern given to the regex engine, as tiktoken does.
    #[cfg(test)]
    fn through_the_regex_engine(&self) -> Tekken {
        let mut t = Tekken::from_toktab(self.inner.tab.clone()).unwrap();
        Arc::get_mut(&mut t.inner).unwrap().split = Splitter::Engine(engine(&t.toktab().pattern.clone()).unwrap());
        t
    }

    /// The tokenizer of an artifact (`META_TOKTAB`).
    pub fn from_store(store: &dyn WeightStore) -> Result<Tekken, FormatError> {
        let b = store.metadata(MetaKind::TokTab).ok_or_else(|| FormatError::Invalid("artifact has no META_TOKTAB".into()))?;
        Tekken::from_toktab(TokTab::decode(b)?)
    }

    pub fn toktab(&self) -> &TokTab {
        &self.inner.tab
    }

    fn bpe(&self, piece: &[u8], memory: &mut Parts, out: &mut Vec<TokenId>) {
        if piece.len() >= LARGE_PIECE {
            self.bpe_large(piece, out)
        } else {
            self.bpe_small(piece, memory, out)
        }
    }

    /// The id of a part that merging has made, or of a byte: each is a token.
    fn id(&self, part: &[u8]) -> TokenId {
        self.inner.first + self.inner.rank(part).expect("a part is a token")
    }

    fn bpe_small(&self, piece: &[u8], memory: &mut Parts, out: &mut Vec<TokenId>) {
        if let Some(r) = self.inner.rank(piece) {
            out.push(self.inner.first + r);
            return;
        }
        let bounds = merge(piece, |b| self.inner.rank(b), 1, memory);
        out.extend(bounds.windows(2).map(|w| self.id(&piece[w[0]..w[1]])));
    }

    /// The merges of [`Tekken::bpe_small`] in the same order, for a long piece: the lowest-ranked pair
    /// first, the leftmost of equals. The parts are a linked list over byte positions and the
    /// candidate pairs sit in a heap ordered by (rank, position); a heap entry is stale once the
    /// pair at its position has another rank.
    fn bpe_large(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        const NONE: u32 = Ranks::NONE;
        let n = piece.len();
        assert!(n < NONE as usize, "a piece of {n} bytes");
        if let Some(r) = self.inner.rank(piece) {
            out.push(self.inner.first + r);
            return;
        }
        if n >= LARGE_PIECE && piece[1..] == piece[..n - 1] && self.bpe_run(piece, out) {
            return;
        }
        // The part that starts at `s` ends where the next one starts, at `next[s]`; the last ends at `n`.
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|s| s.wrapping_sub(1)).collect();
        // The rank of the pair made of the part at `s` and the one after it.
        let pair = |next: &[u32], s: usize| -> u32 {
            let mid = next[s] as usize;
            if mid >= n {
                return NONE;
            }
            self.inner.rank(&piece[s..next[mid] as usize]).unwrap_or(NONE)
        };
        let mut rank: Vec<u32> = (0..n).map(|s| pair(&next, s)).collect();
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = rank.iter().enumerate().filter(|(_, r)| **r != NONE).map(|(s, r)| Reverse((*r, s as u32))).collect();
        while let Some(Reverse((r, at))) = heap.pop() {
            let s = at as usize;
            if rank[s] != r {
                continue;
            }
            // The part after `s` joins it and is no longer a start.
            let gone = next[s] as usize;
            let end = next[gone];
            next[s] = end;
            if (end as usize) < n {
                prev[end as usize] = at;
            }
            rank[gone] = NONE;
            // Two pairs changed: the one that starts at `s` and the one that ends with it.
            let before = if s > 0 { Some(prev[s] as usize) } else { None };
            for changed in std::iter::once(s).chain(before) {
                rank[changed] = pair(&next, changed);
                if rank[changed] != NONE {
                    heap.push(Reverse((rank[changed], changed as u32)));
                }
            }
        }
        let mut s = 0;
        while s < n {
            let end = next[s] as usize;
            out.push(self.id(&piece[s..end]));
            s = end;
        }
    }

    /// A piece of one repeated byte, such as a long run of spaces. Keep the leading equal
    /// parts as a count and their width. Each round of pairing can leave one more part at the
    /// end. These few parts compete for merges by rank and position as in the heap.
    fn bpe_run(&self, piece: &[u8], out: &mut Vec<TokenId>) -> bool {
        let rank = |n| piece.get(..n).and_then(|bytes| self.inner.rank(bytes)).unwrap_or(Ranks::NONE);
        let mut copies = piece.len();
        let mut widths = vec![1];
        loop {
            let w = widths[0];
            let pair = if copies > 1 { rank(2 * w) } else { Ranks::NONE };
            let (other, at) = widths.windows(2).enumerate().map(|(i, p)| (rank(p[0] + p[1]), i)).min().unwrap_or((Ranks::NONE, 0));
            if pair == Ranks::NONE && other == Ranks::NONE {
                break;
            }
            if pair <= other {
                // In a left-to-right pass the only new neighbours before the last pair are
                // a double beside a single or two doubles. If either could go first, use the heap.
                if rank(3 * w) < pair || rank(4 * w) < pair {
                    return false;
                }
                if copies % 2 == 1 {
                    widths.insert(0, w);
                }
                widths[0] *= 2;
                copies /= 2;
            } else if at == 0 && copies > 1 {
                // The last copy joins the first part after it.
                copies -= 1;
                widths[1] += w;
            } else {
                let right = widths.remove(at + 1);
                widths[at] += right;
            }
        }
        out.extend(std::iter::repeat_n(self.id(&piece[..widths[0]]), copies));
        out.extend(widths[1..].iter().map(|&w| self.id(&piece[..w])));
        true
    }

    /// A run of numerals, cut in groups by the pattern's rule and merged group by group.
    fn numerals(&self, run: &str, rule: Numerals, memory: &mut Parts, out: &mut Vec<TokenId>) {
        let mut left = run.chars().count();
        let mut rest = run;
        while left > 0 {
            let take = match rule {
                Numerals::ThreesFromTheEnd => (left - 1) % 3 + 1,
                Numerals::FromTheStart(n) => n.min(left),
            };
            let cut = rest.char_indices().nth(take).map_or(rest.len(), |(at, _)| at);
            self.bpe(&rest.as_bytes()[..cut], memory, out);
            rest = &rest[cut..];
            left -= take;
        }
    }
}

struct TekkenDecoder {
    inner: Arc<Inner>,
    acc: Utf8Accumulator,
}

impl StreamDecoder for TekkenDecoder {
    fn push(&mut self, id: TokenId) -> String {
        self.inner.bytes(id).map_or_else(String::new, |bytes| self.acc.push_bytes(bytes))
    }
    fn finish(&mut self) -> String {
        self.acc.finish()
    }
}

impl Tokenizer for Tekken {
    fn independent_segments(&self) -> bool {
        true
    }

    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut pos = 0;
        let memory = &mut Parts::default();
        let regex = match &self.inner.split {
            Splitter::Engine(regex) => regex,
            Splitter::Automata(split) => {
                while pos < text.len() {
                    let rest = &text[pos..];
                    match split.piece(rest) {
                        Piece::Text(end) => {
                            self.bpe(&rest.as_bytes()[..end], memory, out);
                            pos += end;
                        }
                        Piece::Numerals(end) => {
                            self.numerals(&rest[..end], split.numerals, memory, out);
                            pos += end;
                        }
                    }
                }
                return;
            }
        };
        for m in regex.find_iter(text) {
            match m {
                Ok(m) => {
                    if m.start() > pos {
                        self.bpe(&text.as_bytes()[pos..m.start()], memory, out);
                    }
                    self.bpe(m.as_str().as_bytes(), memory, out);
                    pos = m.end();
                }
                // Backtracking limit: encode the rest as one piece rather than lose text.
                Err(_) => break,
            }
        }
        if pos < text.len() {
            self.bpe(&text.as_bytes()[pos..], memory, out);
        }
    }

    fn special(&self, name: &str) -> Option<TokenId> {
        self.inner.specials.get(name).copied()
    }

    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        Box::new(TekkenDecoder { inner: self.inner.clone(), acc: Utf8Accumulator::default() })
    }

    fn is_special(&self, id: TokenId) -> bool {
        self.inner.bytes(id).is_none()
    }

    fn vocab_size(&self) -> u32 {
        self.inner.tab.vocab_size()
    }

    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.inner.bytes(id).unwrap_or_default().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toktab::{IdLayout, Special};

    /// 256 byte tokens then the merges "ab" (256), "bc" (257), "abc" (258), "cd" (259); 2 specials.
    fn tiny() -> Tekken {
        let mut offsets = vec![0u32];
        let mut bytes = Vec::new();
        let mut push = |t: &[u8]| {
            bytes.extend_from_slice(t);
            offsets.push(bytes.len() as u32);
        };
        for b in 0..=255u8 {
            push(&[b]);
        }
        for t in [b"ab".as_slice(), b"bc", b"abc", b"cd"] {
            push(t);
        }
        let special = |id, text: &str| Special { id, is_control: true, is_text: false, text: text.into() };
        let pattern = r"[a-z]+|\s+(?!\S)|\s+|[^a-z\s]+".into();
        Tekken::from_toktab(TokTab { layout: IdLayout::SpecialsFirst, offsets, bytes, specials: vec![special(0, "<unk>"), special(1, "<s>")], pattern })
            .unwrap()
    }

    fn enc(t: &Tekken, s: &str) -> Vec<u32> {
        let mut v = Vec::new();
        t.encode(s, &mut v);
        v
    }

    #[test]
    fn bpe_merges_by_rank() {
        let t = tiny();
        // ids are rank + 2.
        assert_eq!(enc(&t, "abc"), vec![258 + 2], "ab (256) merges first, then abc (258)");
        // "bcd": bc (257) beats cd (259) → [bc, d].
        assert_eq!(enc(&t, "bcd"), vec![257 + 2, b'd' as u32 + 2]);
        // "abcd": ab → abc → [abc, d]; cd never forms because c is consumed.
        assert_eq!(enc(&t, "abcd"), vec![260, b'd' as u32 + 2]);
        // The split keeps pieces apart: "ab cd" → [ab][ ][cd].
        assert_eq!(enc(&t, "ab cd"), vec![258, b' ' as u32 + 2, 261]);
        assert_eq!(t.special("<s>"), Some(1));
        assert!(t.is_special(1) && !t.is_special(2));
        assert_eq!(t.vocab_size(), 262);
    }

    /// The masks of structured output have 16 bits for the length of a token, and making their index panics.
    #[test]
    fn a_token_of_64_kb_is_refused() {
        let with = |len: usize| {
            let mut tab = tiny().toktab().clone();
            tab.bytes.extend(vec![b'x'; len]);
            tab.offsets.push(tab.bytes.len() as u32);
            Tekken::from_toktab(tab).map(|t| t.vocab_size())
        };
        assert_eq!(with(65_535).unwrap(), 263);
        assert!(matches!(with(65_536), Err(FormatError::Invalid(why)) if why == "tokenizer has a token of 65536 bytes (at most 65535)"));
    }

    /// A long piece is merged in another way than a short one, and may be a token that no merge comes to all the same.
    #[test]
    fn a_piece_that_is_a_token_is_that_token_at_any_length() {
        for len in [LARGE_PIECE - 1, LARGE_PIECE] {
            let mut tab = tiny().toktab().clone();
            tab.bytes.extend(vec![b'x'; len]);
            tab.offsets.push(tab.bytes.len() as u32);
            let t = Tekken::from_toktab(tab).unwrap();
            assert_eq!(enc(&t, &"x".repeat(len)), [260 + 2], "{len} bytes");
        }
    }

    /// The tokenizer of the T-TOK corpus: Tekken's pattern, 256 bytes and 765 merges.
    fn mini() -> Tekken {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok/tekken_mini.json");
        Tekken::from_toktab(TokTab::from_tekken_json(&std::fs::read(path).unwrap()).unwrap()).unwrap()
    }

    /// A small generator, enough to vary test inputs reproducibly.
    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
        fn text(&mut self, alphabet: &[&str], len: usize) -> String {
            (0..len).map(|_| alphabet[self.below(alphabet.len())]).collect()
        }
    }

    #[test]
    fn the_heap_merge_equals_the_scan() {
        let mut rng = Lcg(1);
        for t in [tiny(), mini()] {
            // Few distinct bytes, so that merges abound and equal ranks meet.
            for alphabet in [&["a", "b", "c", "d"][..], &["a"], &["a", "b"], &["e", "t", " ", "the", "in", "é", "1", "\n"], &["ab", "bc", "abc", "cd", "x"]] {
                for len in [1, 2, 3, 5, 17, 64, 255, 256, 257, 700, 1500] {
                    let piece = rng.text(alphabet, len);
                    let (mut scan, mut heap) = (Vec::new(), Vec::new());
                    t.bpe_small(piece.as_bytes(), &mut Parts::default(), &mut scan);
                    t.bpe_large(piece.as_bytes(), &mut heap);
                    assert_eq!(heap, scan, "{piece:?}");
                }
            }
        }
    }

    #[test]
    fn runs_merge_in_rank_order_even_across_the_last_pair() {
        // A shorter tail can win a merge. A newly made pair can also take priority over
        // equal pairs still to its right, in which case the heap must take over.
        for lengths in [&[2, 5, 4, 3][..], &[2, 4, 8, 7, 3], &[3, 2], &[4, 2, 3]] {
            let mut tab = tiny().toktab().clone();
            for &n in lengths {
                tab.bytes.extend(std::iter::repeat_n(b'x', n));
                tab.offsets.push(tab.bytes.len() as u32);
            }
            let t = Tekken::from_toktab(tab).unwrap();
            for n in LARGE_PIECE..LARGE_PIECE + 16 {
                let piece = vec![b'x'; n];
                let (mut scan, mut large) = (Vec::new(), Vec::new());
                t.bpe_small(&piece, &mut Parts::default(), &mut scan);
                t.bpe_large(&piece, &mut large);
                assert_eq!(large, scan, "{n} bytes, ranks {lengths:?}");
            }
        }
    }

    /// Against a map of the standard library: every token, every part of one, and texts that are none. Of tokens that
    /// are there twice the first counts, and an empty one is found too.
    #[test]
    fn ranks_are_found_by_bytes() {
        let mini = mini().toktab().clone();
        // Lengths up to three words of the hash, and equals of each kind.
        let mut tokens: Vec<Vec<u8>> = (0..mini.n_regular()).map(|r| mini.token(r).to_vec()).collect();
        let mut rng = Lcg(5);
        for len in 0..26 {
            tokens.extend((0..60).map(|_| (0..len).map(|_| b"abcz\0\xff"[rng.below(6)]).collect()));
        }
        let mut tab = TokTab { offsets: vec![0], bytes: vec![], ..mini };
        let mut map = std::collections::HashMap::new();
        for (t, rank) in tokens.iter().zip(0u32..) {
            tab.bytes.extend_from_slice(t);
            tab.offsets.push(tab.bytes.len() as u32);
            map.entry(t.clone()).or_insert(rank);
        }
        assert!(tokens.len() - map.len() > 100, "{} tokens are there twice", tokens.len() - map.len());
        let ranks = Ranks::of(&tab);
        assert!(ranks.slots.iter().filter(|s| s.1 != Ranks::NONE).count() * 2 <= ranks.slots.len());
        let check = |t: &[u8]| assert_eq!(ranks.get(&tab, t), map.get(t).copied(), "{t:?}");
        for t in &tokens {
            (0..=t.len()).for_each(|n| [&t[..n], &t[n..]].into_iter().for_each(check));
            check(&[t, &b"a"[..]].concat());
        }
        for a in 0..=255u8 {
            check(&[a]);
            (0..=255u8).for_each(|b| check(&[a, b]));
        }
    }

    /// Whoever knows what the hashes begin with can make any number of tokens that have the same one.
    #[test]
    fn tokens_made_to_meet_in_the_table_do_not() {
        let mut tab = mini().toktab().clone();
        for i in 0..20_000u64 {
            // The second word takes back what the first one made of the hash.
            let token = [i.to_le_bytes(), fold(16, i).to_le_bytes()].concat();
            assert_eq!(hash(0, &token), 0);
            tab.bytes.extend(token);
            tab.offsets.push(tab.bytes.len() as u32);
        }
        let ranks = Ranks::of(&tab);
        let longest = ranks.slots.split(|s| s.1 == Ranks::NONE).map(<[_]>::len).max().unwrap();
        assert!(longest < 500, "{longest} tokens in a row");
        assert!((0..tab.n_regular()).all(|r| ranks.get(&tab, tab.token(r)) == Some(r)));
    }

    #[test]
    fn long_pieces_take_the_heap_and_cost_little() {
        let t = mini();
        let piece = "na".repeat(400_000);
        let started = std::time::Instant::now();
        let ids = enc(&t, &piece);
        // The scan needs some 10¹¹ steps for this piece; the bound only has to tell minutes from a moment.
        assert!(started.elapsed().as_secs() < 20, "{:?} for one piece of 800,000 bytes", started.elapsed());
        let mut d = t.decode_stream();
        let mut back: String = ids.iter().map(|&i| d.push(i)).collect();
        back.push_str(&d.finish());
        assert!(back == piece, "the ids decode to the piece");
    }

    /// The same vocabulary behind each of the known patterns.
    fn known() -> [Tekken; 3] {
        let tab = mini().toktab().clone();
        [TEKKEN_PATTERN, MUSE_GLIMMER_PATTERN, QWEN4_PATTERN].map(|p| Tekken::from_toktab(TokTab { pattern: p.into(), ..tab.clone() }).unwrap())
    }

    fn split(t: &Tekken) -> Option<&Split> {
        match &t.inner.split {
            Splitter::Automata(split) => Some(split),
            Splitter::Engine(_) => None,
        }
    }

    #[test]
    fn a_known_pattern_is_recognised() {
        assert!(split(&mini()).is_some(), "tekken_mini.json carries the model's pattern");
        assert!(split(&tiny()).is_none(), "another pattern goes to the regex engine");
        assert!(split(&mini().through_the_regex_engine()).is_none());
        let rules = known().map(|t| split(&t).map(|s| s.numerals));
        assert_eq!(rules, [Some(Numerals::ThreesFromTheEnd), Some(Numerals::FromTheStart(3)), Some(Numerals::FromTheStart(1))]);
        let bad = TokTab { pattern: "(".into(), ..tiny().toktab().clone() };
        assert!(matches!(Tekken::from_toktab(bad), Err(FormatError::Invalid(m)) if m.starts_with("tokenizer pattern: ")));
    }

    /// Characters of every kind the patterns tell apart, several of each, and the letters of the
    /// contractions, for which `ſ` is an `s`.
    const KINDS: [&str; 67] = [
        "a", "b", "z", "é", "ß", "A", "B", "Z", "É", "Σ", "ǅ", "ʰ", "ˑ", "中", "文", "あ", "ا", "\u{301}", "\u{308}", "\u{94d}", "0", "1", "7", "9", "٣", "²",
        "Ⅷ", "５", "𝟙", "½", " ", " ", " ", "\t", "\n", "\r", "\u{a0}", "\u{2028}", "\u{3000}", "\u{b}", ".", ",", "!", "-", "/", "'", "\"", "(", "_", "€",
        "😀", "\u{200d}", "\u{0}", "\u{7f}", "\u{feff}", "\u{ad}", "'s", "'S", "'ſ", "'t", "'RE", "'v", "'ll", "l", "e", "d", "'m",
    ];

    /// What ASCII decides by itself is what the automata find, at every position of a text, and it decides most of them.
    #[test]
    fn ascii_pieces_are_those_of_the_automata() {
        const MORE: [&str; 9] = ["/", "//", "\r\n", "\u{c}", "\u{1c}", "\u{1f}", "\u{85}", "Aa", "aB"];
        let kinds: Vec<&str> = KINDS.into_iter().chain(MORE).collect();
        let ascii: Vec<&str> = kinds.iter().copied().filter(|k| k.is_ascii()).collect();
        for t in known() {
            let split = split(&t).unwrap();
            let mut rng = Lcg(9);
            let (mut decided, mut left) = ([0u32; 2], [0u32; 2]);
            for round in 0..20_000 {
                let plain = round % 2 == 0;
                let len = 1 + rng.below(12);
                let text = rng.text(if plain { &ascii } else { &kinds }, len);
                for (at, _) in text.char_indices() {
                    match split.ascii_piece(&text.as_bytes()[at..]) {
                        Some(piece) => {
                            assert_eq!(piece, split.automatic_piece(&text[at..]), "{:?} by {:?}", &text[at..], split.ascii);
                            decided[usize::from(plain)] += 1;
                        }
                        None => {
                            assert!(!plain || split.ascii.contractions && text[at..].contains('\''), "{:?} is left to the automata", &text[at..]);
                            left[usize::from(plain)] += 1;
                        }
                    }
                }
            }
            assert!(decided[1] > 3 * left[1] && decided[0] > 10_000 && left[0] > 10_000, "{decided:?} {left:?}");
        }
    }

    fn split_is_the_regex_engines(t: &Tekken) {
        let engine = t.through_the_regex_engine();
        let mut rng = Lcg(3);
        let mut pieces = 0;
        for round in 0..30_000 {
            // Short texts try every neighbourhood of two or three kinds; longer ones, runs.
            let len = if round % 3 == 0 { 1 + rng.below(4) } else { 1 + rng.below(40) };
            let text = rng.text(&KINDS, len);
            let (ours, theirs) = (enc(t, &text), enc(&engine, &text));
            assert_eq!(ours, theirs, "{text:?}");
            pieces += ours.len();
        }
        assert!(pieces > 100_000);
        // Every pair of kinds, and every pair around a run of each kind.
        for a in KINDS {
            for b in KINDS {
                for text in [format!("{a}{b}"), format!("{a}{a}{b}"), format!("{a}{b}{b}{b}{b}{a}"), format!("x{a}{b}"), format!("{a}{b} y")] {
                    assert_eq!(enc(t, &text), enc(&engine, &text), "{text:?}");
                }
            }
        }
    }

    #[test]
    fn tekkens_split_is_the_regex_engines() {
        split_is_the_regex_engines(&known()[0]);
    }

    #[test]
    fn muse_glimmers_split_is_the_regex_engines() {
        split_is_the_regex_engines(&known()[1]);
    }

    #[test]
    fn qwen4s_split_is_the_regex_engines() {
        split_is_the_regex_engines(&known()[2]);
    }

    #[test]
    fn numeral_runs_are_cut_as_the_pattern_cuts_them() {
        for t in known() {
            let engine = t.through_the_regex_engine();
            // Run lengths around the multiples of three, alone and between other things.
            for len in 0..=40 {
                for (before, after) in [("", ""), ("a", "b"), (" ", " "), ("x ", ".5"), ("-", "\n"), ("é", "中"), ("1,", ",1")] {
                    let text = format!("{before}{}{after}", "7".repeat(len));
                    assert_eq!(enc(&t, &text), enc(&engine, &text), "{text:?}");
                }
            }
            let run = "0123456789٣²Ⅷ５".repeat(150);
            assert!(enc(&t, &run) == enc(&engine, &run), "a run of 2,100 numerals of several scripts");
        }
        // A long run costs what its length says; the look-ahead of Tekken's pattern would make this minutes.
        let t = mini();
        let digits = "1234567890".repeat(30_000);
        let started = std::time::Instant::now();
        let ids = enc(&t, &digits);
        assert!(started.elapsed().as_secs() < 20, "{:?} for 300,000 digits", started.elapsed());
        let groups: Vec<u32> = digits.as_bytes().chunks(3).flat_map(|group| enc(&t, std::str::from_utf8(group).unwrap())).collect();
        assert!(ids == groups, "300,000 digits are 100,000 groups of three");
    }

    #[test]
    fn runs_beyond_the_regex_engines_reach_are_split_all_the_same() {
        // What the three patterns say about blanks and runs of one kind is the same.
        std::thread::scope(|s| known().into_iter().for_each(|t| drop(s.spawn(move || long_runs(&t)))));
    }

    fn long_runs(t: &Tekken) {
        let engine = t.through_the_regex_engine();
        let piece = |s: &str| {
            let mut ids = Vec::new();
            t.bpe(s.as_bytes(), &mut Parts::default(), &mut ids);
            ids
        };
        const BEYOND: usize = 1_000_100;
        // What `\s+(?!\S)` matches before a word: the run without its last space, which goes with the word.
        let spaces_then_word = |run: usize| format!("x{}y z", " ".repeat(run));
        let expected = |run: usize| [enc(t, "x"), piece(&" ".repeat(run - 1)), enc(t, " y z")].concat();
        // Within the engine's reach, that is what the engine does, and what we do...
        let within = spaces_then_word(900_000);
        assert!(enc(&engine, &within) == expected(900_000) && enc(t, &within) == expected(900_000));
        // ...and beyond it, where the engine gives up (tiktoken: "Regex error while tokenizing"), the same holds.
        let beyond = spaces_then_word(BEYOND);
        let Splitter::Engine(regex) = &engine.inner.split else { panic!("the engine was asked for") };
        assert!(regex.find_from_pos(&beyond, 1).is_err(), "the engine gives up on this run");
        assert!(enc(t, &beyond) == expected(BEYOND));
        // At the end of the text the whole run is one piece.
        assert!(enc(t, &format!("x{}", "\t".repeat(BEYOND))) == [enc(t, "x"), piece(&"\t".repeat(BEYOND))].concat());
        // A line end takes the whitespace before it; the run after it is split as above.
        let around_a_line_end = format!("x \n{}y", " ".repeat(BEYOND));
        assert!(enc(t, &around_a_line_end) == [enc(t, "x"), piece(" \n"), piece(&" ".repeat(BEYOND - 1)), enc(t, " y")].concat());
        let before_a_line_end = format!("x{}\ny", " ".repeat(BEYOND));
        assert!(enc(t, &before_a_line_end) == [enc(t, "x"), piece(&format!("{}\n", " ".repeat(BEYOND))), enc(t, "y")].concat());
        // Words, punctuation and line ends longer than the engine's stack are single pieces, as for tiktoken.
        for unit in ["a", "Q", "中", "!", "\n"] {
            let run = unit.repeat(BEYOND);
            assert!(enc(t, &format!("{run} end")) == [piece(&run), enc(t, " end")].concat(), "a run of {unit:?}");
        }
    }

    #[test]
    fn stream_decoding_holds_back_partial_utf8() {
        let t = tiny();
        let ids = enc(&t, "é!");
        assert_eq!(ids.len(), 3, "é is two byte tokens");
        let mut d = t.decode_stream();
        assert_eq!(d.push(ids[0]), "");
        assert_eq!(d.push(ids[1]), "é");
        assert_eq!(d.push(1), "", "specials decode to nothing");
        assert_eq!(d.push(ids[2]), "!");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn real_tokenizer_round_trips_if_present() {
        let p = std::path::PathBuf::from(std::env::var("SPARKPLUG_TEKKEN_JSON").unwrap_or_else(|_| "/path/to/nemochonk-nano/tekken.json".to_owned()));
        if !p.exists() {
            eprintln!("skipped: {} not present", p.display());
            return;
        }
        let t = Tekken::from_toktab(TokTab::from_tekken_json(&std::fs::read(p).unwrap()).unwrap()).unwrap();
        assert_eq!(t.vocab_size(), 262_144);
        assert_eq!((t.special("<unk>"), t.special("<s>"), t.special("</s>"), t.special("[INST]")), (Some(0), Some(1), Some(2), Some(3)));
        for s in ["Hello, world!", "  leading spaces and\nnewlines\n\n", "Ünïcödé — 日本語のテキスト 🚀", "x = f(3.14159) // 42"] {
            let ids = enc(&t, s);
            assert!(ids.iter().all(|i| (1000..262_144).contains(i)));
            assert!(ids.len() < s.len(), "BPE compresses {s:?}");
            let mut d = t.decode_stream();
            let mut out: String = ids.iter().map(|&i| d.push(i)).collect();
            out.push_str(&d.finish());
            assert_eq!(out, s);
        }
        // Single bytes are ranks 0..256: "\x01" encodes to rank 1 → id 1001.
        assert_eq!(enc(&t, "\u{1}"), vec![1001]);
    }
}

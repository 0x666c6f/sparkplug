//! The byte-level BPE tokenizer over `META_TOKTAB`: regex split, then merges by rank (tiktoken's
//! rule). It runs Tekken, whose regular ids follow the special ones, and what a Hugging Face
//! `tokenizer.json` describes, whose regular ids come first ([`IdLayout`]).
//!
//! The ids are tiktoken's for every text tiktoken encodes (T-TOK, `tests/golden/ttok/`), and those
//! of Hugging Face's `tokenizers` (`tests/tokenizer_json.rs`). Two things are done differently, so
//! that a prompt costs time in proportion to its length whatever it is made of:
//!
//! - a piece of [`LARGE_PIECE`] bytes or more is merged with a heap, O(n log n), where the scan of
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
use std::collections::{BinaryHeap, HashMap};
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
}

macro_rules! known {
    ($numerals:expr, $first:literal, $second:literal, $number:literal, $punctuation:literal, $line_end:literal) => {
        Known {
            pattern: concat!($first, "|", $second, "|", $number, "|", $punctuation, "|", $line_end, r"|\s+(?!\S)|\s+"),
            plain: concat!(r"\A(?:", $first, "|", $second, "|", $punctuation, "|", $line_end, ")"),
            numerals: $numerals,
        }
    };
}

const TEKKEN: Known = known!(
    Numerals::ThreesFromTheEnd,
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+"
);

const MUSE_GLIMMER: Known = known!(
    Numerals::FromTheStart(3),
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+"
);

const QWEN4: Known = known!(
    Numerals::FromTheStart(1),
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

/// The piece at the start of a text.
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
}

impl Split {
    /// The split of `pattern`, if it is one of the [`KNOWN`] ones.
    fn of(pattern: &str) -> Option<Split> {
        let known = KNOWN.into_iter().find(|k| k.pattern == pattern)?;
        let automaton = |p: &str| fancy_regex::Regex::new(p).expect("a constant pattern");
        Some(Split { plain: automaton(known.plain), run: automaton(r"\A\p{N}+"), spaces: automaton(r"\A\s+"), numerals: known.numerals })
    }

    /// The piece that `rest`, which is not empty, starts with.
    fn piece(&self, rest: &str) -> Piece {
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

/// Merges the bytes of `piece`: always the pair of neighbours that joins to the token of the lowest
/// rank, the leftmost of equals (tiktoken's `_byte_pair_merge`), until no pair joins or only `parts`
/// parts are left. Returns the parts' boundaries, 0 and the piece's length among them.
pub(crate) fn merge(piece: &[u8], rank: impl Fn(&[u8]) -> Option<u32>, parts: usize) -> Vec<usize> {
    let mut bounds: Vec<usize> = (0..=piece.len()).collect();
    // The rank of the pair of parts that starts at boundary `i`.
    let pair = |b: &[usize], i: usize| if i + 2 < b.len() { rank(&piece[b[i]..b[i + 2]]).unwrap_or(u32::MAX) } else { u32::MAX };
    let mut ranks: Vec<u32> = (0..bounds.len()).map(|i| pair(&bounds, i)).collect();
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
        ranks[at] = pair(&bounds, at);
        if at > 0 {
            ranks[at - 1] = pair(&bounds, at - 1);
        }
    }
    bounds
}

struct Inner {
    tab: TokTab,
    /// The id of rank 0.
    first: u32,
    ranks: HashMap<Vec<u8>, u32>,
    regex: fancy_regex::Regex,
    /// Only for a [`KNOWN`] pattern: any other is left to the regex engine.
    split: Option<Split>,
    specials: HashMap<String, u32>,
    /// By id, the special tokens that decode to their text.
    texts: HashMap<u32, String>,
}

impl Inner {
    /// The bytes a token stands for; `None` for a control token and for an id without a token.
    fn bytes(&self, id: TokenId) -> Option<&[u8]> {
        match id.checked_sub(self.first) {
            Some(rank) if rank < self.tab.n_regular() => Some(self.tab.token(rank)),
            _ => self.texts.get(&id).map(|t| t.as_bytes()),
        }
    }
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
        let regex = fancy_regex::Regex::new(&tab.pattern).map_err(|e| FormatError::Invalid(format!("tokenizer pattern: {e}")))?;
        let mut ranks = HashMap::with_capacity(tab.n_regular() as usize);
        for r in 0..tab.n_regular() {
            ranks.entry(tab.token(r).to_vec()).or_insert(r);
        }
        for b in 0..=255u8 {
            if !ranks.contains_key(&[b][..]) {
                return Err(FormatError::Invalid(format!("tokenizer has no token for byte {b:#04x}")));
            }
        }
        let specials = tab.specials.iter().map(|s| (s.text.clone(), s.id)).collect();
        let texts = tab.specials.iter().filter(|s| s.is_text).map(|s| (s.id, s.text.clone())).collect();
        Ok(Tekken { inner: Arc::new(Inner { first: tab.first_regular(), split: Split::of(&tab.pattern), tab, ranks, regex, specials, texts }) })
    }

    /// The same tokenizer with the pattern given to the regex engine, as tiktoken does.
    #[cfg(test)]
    fn through_the_regex_engine(&self) -> Tekken {
        let mut t = Tekken::from_toktab(self.inner.tab.clone()).unwrap();
        Arc::get_mut(&mut t.inner).unwrap().split = None;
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

    fn bpe(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        if piece.len() >= LARGE_PIECE {
            self.bpe_large(piece, out)
        } else {
            self.bpe_small(piece, out)
        }
    }

    fn bpe_small(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        let Inner { ranks, first, .. } = &*self.inner;
        if let Some(&r) = ranks.get(piece) {
            out.push(first + r);
            return;
        }
        let bounds = merge(piece, |b| ranks.get(b).copied(), 1);
        out.extend(bounds.windows(2).map(|w| first + ranks[&piece[w[0]..w[1]]]));
    }

    /// The merges of [`Tekken::bpe_small`] in the same order, for a long piece: the lowest-ranked pair
    /// first, the leftmost of equals. The parts are a linked list over byte positions and the
    /// candidate pairs sit in a heap ordered by (rank, position); a heap entry is stale once the
    /// pair at its position has another rank.
    fn bpe_large(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        const NONE: u32 = u32::MAX;
        let (ranks, n) = (&self.inner.ranks, piece.len());
        assert!(n < NONE as usize, "a piece of {n} bytes");
        // The part that starts at `s` ends where the next one starts, at `next[s]`; the last ends at `n`.
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|s| s.wrapping_sub(1)).collect();
        // The rank of the pair made of the part at `s` and the one after it.
        let pair = |next: &[u32], s: usize| -> u32 {
            let mid = next[s] as usize;
            if mid >= n {
                return NONE;
            }
            ranks.get(&piece[s..next[mid] as usize]).copied().unwrap_or(NONE)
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
            out.push(self.inner.first + ranks[&piece[s..end]]);
            s = end;
        }
    }

    /// A run of numerals, cut in groups by the pattern's rule and merged group by group.
    fn numerals(&self, run: &str, rule: Numerals, out: &mut Vec<TokenId>) {
        let mut left = run.chars().count();
        let mut rest = run;
        while left > 0 {
            let take = match rule {
                Numerals::ThreesFromTheEnd => (left - 1) % 3 + 1,
                Numerals::FromTheStart(n) => n.min(left),
            };
            let cut = rest.char_indices().nth(take).map_or(rest.len(), |(at, _)| at);
            self.bpe(&rest.as_bytes()[..cut], out);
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
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut pos = 0;
        if let Some(split) = &self.inner.split {
            while pos < text.len() {
                let rest = &text[pos..];
                match split.piece(rest) {
                    Piece::Text(end) => {
                        self.bpe(&rest.as_bytes()[..end], out);
                        pos += end;
                    }
                    Piece::Numerals(end) => {
                        self.numerals(&rest[..end], split.numerals, out);
                        pos += end;
                    }
                }
            }
            return;
        }
        for m in self.inner.regex.find_iter(text) {
            match m {
                Ok(m) => {
                    if m.start() > pos {
                        self.bpe(&text.as_bytes()[pos..m.start()], out);
                    }
                    self.bpe(m.as_str().as_bytes(), out);
                    pos = m.end();
                }
                // Backtracking limit: encode the rest as one piece rather than lose text.
                Err(_) => break,
            }
        }
        if pos < text.len() {
            self.bpe(&text.as_bytes()[pos..], out);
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
                    t.bpe_small(piece.as_bytes(), &mut scan);
                    t.bpe_large(piece.as_bytes(), &mut heap);
                    assert_eq!(heap, scan, "{piece:?}");
                }
            }
        }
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

    #[test]
    fn a_known_pattern_is_recognised() {
        assert!(mini().inner.split.is_some(), "tekken_mini.json carries the model's pattern");
        assert!(tiny().inner.split.is_none(), "another pattern goes to the regex engine");
        assert!(mini().through_the_regex_engine().inner.split.is_none());
        let rules = known().map(|t| t.inner.split.as_ref().map(|s| s.numerals));
        assert_eq!(rules, [Some(Numerals::ThreesFromTheEnd), Some(Numerals::FromTheStart(3)), Some(Numerals::FromTheStart(1))]);
    }

    /// Characters of every kind the patterns tell apart, several of each, and the letters of the
    /// contractions, for which `ſ` is an `s`.
    const KINDS: [&str; 67] = [
        "a", "b", "z", "é", "ß", "A", "B", "Z", "É", "Σ", "ǅ", "ʰ", "ˑ", "中", "文", "あ", "ا", "\u{301}", "\u{308}", "\u{94d}", "0", "1", "7", "9", "٣", "²",
        "Ⅷ", "５", "𝟙", "½", " ", " ", " ", "\t", "\n", "\r", "\u{a0}", "\u{2028}", "\u{3000}", "\u{b}", ".", ",", "!", "-", "/", "'", "\"", "(", "_", "€",
        "😀", "\u{200d}", "\u{0}", "\u{7f}", "\u{feff}", "\u{ad}", "'s", "'S", "'ſ", "'t", "'RE", "'v", "'ll", "l", "e", "d", "'m",
    ];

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
            t.bpe(s.as_bytes(), &mut ids);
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
        assert!(engine.inner.regex.find_from_pos(&beyond, 1).is_err(), "the engine gives up on this run");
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

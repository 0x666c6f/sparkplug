//! The inside of a JSON string, byte by byte: a small automaton for escapes and UTF-8, the
//! character it is in the middle of, and the declared strings the content is still a prefix of.
use crate::NONE;

/// States of the automaton. Between two characters it is in [`PLAIN`]; the others are in the
/// middle of one, and each says exactly which bytes may follow.
pub(crate) const PLAIN: u8 = 0;
/// After a backslash.
const ESCAPE: u8 = 1;
/// After `\u` and 0 to 3 hexadecimal digits; `HEX_D` after a first digit `d`, where a second of 8
/// to b begins a surrogate pair and one of c to f would be half of one.
const HEX0: u8 = 2;
const HEX1: u8 = 3;
const HEX_D: u8 = 4;
const HEX2: u8 = 5;
const HEX3: u8 = 6;
/// In the first half of a surrogate pair, after 2 and 3 digits.
const HIGH2: u8 = 7;
const HIGH3: u8 = 8;
/// After the first half; after the backslash, the `u` and 1 to 3 digits of the second.
const PAIR: u8 = 9;
const PAIR_ESCAPE: u8 = 10;
const LOW0: u8 = 11;
const LOW1: u8 = 12;
const LOW2: u8 = 13;
const LOW3: u8 = 14;
/// Continuation bytes to come in UTF-8, and the lead bytes that restrict the first of them.
const TAIL1: u8 = 15;
const TAIL2: u8 = 16;
const TAIL3: u8 = 17;
const LEAD_E0: u8 = 18;
const LEAD_ED: u8 = 19;
const LEAD_F0: u8 = 20;
const LEAD_F4: u8 = 21;
/// Number of states.
pub(crate) const STATES: usize = 22;
/// The quote that ends the string.
pub(crate) const CLOSED: u8 = 254;
pub(crate) const BROKEN: u8 = 255;

const MAX_CHAR: u32 = 0x10ffff;

const fn hex(b: u8) -> u32 {
    match b {
        b'0'..=b'9' => (b - b'0') as u32,
        b'a'..=b'f' => (b - b'a') as u32 + 10,
        b'A'..=b'F' => (b - b'A') as u32 + 10,
        _ => NONE,
    }
}

const fn next_state(state: u8, b: u8) -> u8 {
    let digit = hex(b);
    let tail = b >= 0x80 && b <= 0xbf;
    match state {
        PLAIN => match b {
            b'"' => CLOSED,
            b'\\' => ESCAPE,
            0x20..=0x7f => PLAIN,
            0xc2..=0xdf => TAIL1,
            0xe0 => LEAD_E0,
            0xed => LEAD_ED,
            0xe1..=0xef => TAIL2,
            0xf0 => LEAD_F0,
            0xf1..=0xf3 => TAIL3,
            0xf4 => LEAD_F4,
            _ => BROKEN,
        },
        ESCAPE => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => PLAIN,
            b'u' => HEX0,
            _ => BROKEN,
        },
        PAIR if b == b'\\' => PAIR_ESCAPE,
        PAIR_ESCAPE if b == b'u' => LOW0,
        HEX0 | LOW0 | HEX1 | HEX_D | HEX2 | HEX3 | HIGH2 | HIGH3 | LOW1 | LOW2 | LOW3 if digit != NONE => match state {
            HEX0 if digit == 0xd => HEX_D,
            HEX0 => HEX1,
            HEX1 => HEX2,
            HEX_D if digit < 8 => HEX2,
            HEX_D if digit < 12 => HIGH2,
            HEX2 => HEX3,
            HEX3 | LOW3 => PLAIN,
            HIGH2 => HIGH3,
            HIGH3 => PAIR,
            LOW0 if digit == 0xd => LOW1,
            LOW1 if digit >= 12 => LOW2,
            LOW2 => LOW3,
            _ => BROKEN,
        },
        TAIL1 if tail => PLAIN,
        TAIL2 if tail => TAIL1,
        TAIL3 if tail => TAIL2,
        LEAD_E0 if tail && b >= 0xa0 => TAIL1,
        LEAD_ED if tail && b < 0xa0 => TAIL1,
        LEAD_F0 if tail && b >= 0x90 => TAIL2,
        LEAD_F4 if tail && b < 0x90 => TAIL2,
        _ => BROKEN,
    }
}

const fn table() -> [[u8; 256]; STATES] {
    let mut t = [[BROKEN; 256]; STATES];
    let mut state = 0;
    while state < STATES {
        let mut b = 0;
        while b < 256 {
            t[state][b] = next_state(state as u8, b as u8);
            b += 1;
        }
        state += 1;
    }
    t
}

static NEXT: [[u8; 256]; STATES] = table();

/// The state after `b`, or [`CLOSED`] or [`BROKEN`].
#[inline]
pub(crate) fn after(state: u8, b: u8) -> u8 {
    NEXT[state as usize][b as usize]
}

/// The same for a text that stands as it is, without quotes and escapes: it is UTF-8 and nothing else.
pub(crate) fn after_bare(state: u8, b: u8) -> u8 {
    if state == PLAIN && b < 0x80 {
        PLAIN
    } else {
        after(state, b)
    }
}

/// A place inside a string: the state of the automaton, and the bits of the character that the
/// bytes since the last boundary have fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Chars {
    pub state: u8,
    bits: u32,
}

/// What a byte did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Turn {
    Broken,
    /// The string ends.
    Closed,
    /// In the middle of a character.
    Partial,
    /// The end of the character. It is `short` if this is how JSON writes it with the fewest
    /// bytes (of the short escapes, and of `\u` with lower case digits where there is none).
    Char {
        char: u32,
        short: bool,
    },
}

/// The control characters with an escape of two bytes.
fn has_short_escape(c: u32) -> bool {
    matches!(c, 8 | 9 | 10 | 12 | 13)
}

impl Chars {
    /// Between two characters.
    pub fn at_boundary(&self) -> bool {
        self.state == PLAIN
    }

    #[inline]
    pub fn step(&mut self, b: u8) -> Turn {
        let from = self.state;
        let to = after(from, b);
        if to >= CLOSED {
            return if to == CLOSED { Turn::Closed } else { Turn::Broken };
        }
        self.state = to;
        if from == PLAIN {
            if to == PLAIN {
                return Turn::Char { char: b as u32, short: true };
            }
            // The payload of a lead byte; nothing for a backslash.
            self.bits = match to {
                ESCAPE => 0,
                TAIL1 => b as u32 & 0x1f,
                TAIL2 | LEAD_E0 | LEAD_ED => b as u32 & 0x0f,
                _ => b as u32 & 0x07,
            };
            return Turn::Partial;
        }
        if from >= TAIL1 {
            self.bits = self.bits << 6 | (b as u32 & 0x3f);
            return if to == PLAIN { Turn::Char { char: self.bits, short: true } } else { Turn::Partial };
        }
        match from {
            ESCAPE if to == PLAIN => {
                let char = match b {
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => 10,
                    b'r' => 13,
                    b't' => 9,
                    _ => b as u32,
                };
                Turn::Char { char, short: b != b'/' }
            }
            ESCAPE | PAIR | PAIR_ESCAPE | LOW0 => Turn::Partial,
            // Two bits of ten: the second digit is one of four.
            HEX_D if to == HIGH2 => {
                self.bits = hex(b) & 3;
                Turn::Partial
            }
            LOW1 => {
                self.bits = self.bits << 2 | (hex(b) & 3);
                Turn::Partial
            }
            _ => {
                self.bits = self.bits << 4 | hex(b);
                match (from, to) {
                    (LOW3, _) => Turn::Char { char: 0x10000 + self.bits, short: false },
                    (_, PLAIN) => Turn::Char { char: self.bits, short: self.bits < 0x20 && !has_short_escape(self.bits) && !b.is_ascii_uppercase() },
                    _ => Turn::Partial,
                }
            }
        }
    }

    /// The same where the text stands as it is, without quotes and escapes, and has no end of its own.
    pub fn step_bare(&mut self, b: u8) -> Turn {
        if self.state == PLAIN && b < 0x80 {
            return Turn::Char { char: b as u32, short: true };
        }
        self.step(b)
    }

    /// The characters that the one begun can still become, as one or two ranges (the second may be
    /// empty).
    fn candidates(&self) -> [(u32, u32); 2] {
        let known = |base: u32, open_bits: u32| [(base + (self.bits << open_bits), base + (self.bits << open_bits) + (1 << open_bits) - 1), (1, 0)];
        match self.state {
            ESCAPE | HEX0 => [(0, MAX_CHAR), (1, 0)],
            HEX1 => known(0, 12),
            HEX_D => [(0xd000, 0xd7ff), (0x10000, MAX_CHAR)],
            HEX2 => known(0, 8),
            HEX3 => known(0, 4),
            HIGH2 => known(0x10000, 18),
            HIGH3 => known(0x10000, 14),
            PAIR | PAIR_ESCAPE | LOW0 | LOW1 => known(0x10000, 10),
            LOW2 => known(0x10000, 8),
            LOW3 => known(0x10000, 4),
            TAIL1 => known(0, 6),
            TAIL2 => known(0, 12),
            TAIL3 => known(0, 18),
            LEAD_E0 => [(0x800, 0xfff), (1, 0)],
            LEAD_ED => [(0xd000, 0xd7ff), (1, 0)],
            LEAD_F0 => [(0x10000, 0x3ffff), (1, 0)],
            LEAD_F4 => [(0x100000, MAX_CHAR), (1, 0)],
            _ => [(1, 0), (1, 0)],
        }
    }

    /// Whether `c`, written with the fewest bytes, begins with the bytes since the last boundary.
    fn may_be_short(&self, c: u32) -> bool {
        match self.state {
            ESCAPE => c < 0x20 || c == b'"' as u32 || c == b'\\' as u32,
            HEX0 | HEX1 | HEX2 | HEX3 => c < 0x20 && !has_short_escape(c),
            _ => self.state >= TAIL1,
        }
    }
}

/// The strings a grammar spells out (names of members, string constants), sorted, and a trie over
/// their characters. The number of a string is its rank. The strings below a node of the trie have
/// consecutive ranks, and so do the strings below neighbouring children.
#[derive(Debug, Clone, Default)]
pub(crate) struct Strings {
    /// Per node: the first of its children, which are consecutive, in the order of their
    /// characters, and end where those of the next node start.
    children: Vec<u32>,
    /// Per node: the character that leads to it.
    chars: Vec<u32>,
    /// Per node: the ranks below it, the first being the string that ends here if `ends`.
    below: Vec<(u32, u32)>,
    ends: Vec<bool>,
    /// Per node: bit n if a string ends n characters further on; bit 63 also for more than that.
    ahead: Vec<u64>,
}

pub(crate) const ROOT: u32 = 0;

impl Strings {
    pub fn heap_bytes(&self) -> usize {
        use crate::grammar::reserved;
        reserved(&self.children) + reserved(&self.chars) + reserved(&self.below) + reserved(&self.ends) + reserved(&self.ahead)
    }

    /// `sorted` strings, each once.
    pub fn new(sorted: &[&str]) -> Strings {
        debug_assert!(sorted.windows(2).all(|w| w[0] < w[1]));
        let text: Vec<Vec<u32>> = sorted.iter().map(|s| s.chars().map(|c| c as u32).collect()).collect();
        let mut s = Strings::default();
        s.chars.push(0);
        s.below.push((0, text.len() as u32));
        // Breadth first, so that the children of a node are consecutive.
        let (mut node, mut depth, mut level_end) = (0, 0, 1);
        while node < s.below.len() {
            if node == level_end {
                (depth, level_end) = (depth + 1, s.below.len());
            }
            let (mut at, end) = s.below[node];
            let ends = at < end && text[at as usize].len() == depth;
            s.ends.push(ends);
            at += ends as u32;
            s.children.push(s.below.len() as u32);
            while at < end {
                let c = text[at as usize][depth];
                let next = at + text[at as usize..end as usize].iter().take_while(|t| t[depth] == c).count() as u32;
                s.chars.push(c);
                s.below.push((at, next));
                at = next;
            }
            node += 1;
        }
        s.children.push(s.below.len() as u32);
        s.ahead = s.ends.iter().map(|ends| *ends as u64).collect();
        // Children come after their parents.
        for node in (0..s.ends.len()).rev() {
            for child in s.children[node]..s.children[node + 1] {
                let further = s.ahead[child as usize];
                s.ahead[node] |= further << 1 | further & 1 << 63;
            }
        }
        s
    }

    fn children(&self, node: u32) -> (usize, usize) {
        (self.children[node as usize] as usize, self.children[node as usize + 1] as usize)
    }

    /// The node after `c`, or [`NONE`]; also from [`NONE`].
    #[inline]
    pub fn child(&self, node: u32, c: u32) -> u32 {
        if node == NONE {
            return NONE;
        }
        let (start, end) = self.children(node);
        match self.chars[start..end].binary_search(&c) {
            Ok(i) => (start + i) as u32,
            Err(_) => NONE,
        }
    }

    /// The ranks of the strings that begin with the content up to `node`: the first, and the one after the last.
    pub fn below(&self, node: u32) -> (u32, u32) {
        self.below[node as usize]
    }

    /// How many characters may follow the content up to `node` on the way to a string.
    pub fn branches(&self, node: u32) -> u32 {
        let (start, end) = self.children(node);
        (end - start) as u32
    }

    /// How many characters after the content up to `node` a string ends: bit n for n, and bit 63
    /// also for more.
    #[inline]
    pub fn ahead(&self, node: u32) -> u64 {
        if node == NONE {
            0
        } else {
            self.ahead[node as usize]
        }
    }

    /// The rank of the string that ends at `node`, or [`NONE`].
    #[inline]
    pub fn rank(&self, node: u32) -> u32 {
        if node != NONE && self.ends[node as usize] {
            return self.below[node as usize].0;
        }
        NONE
    }

    /// Whether `wanted` holds for some range of ranks that, together, are the strings that the
    /// content can still become: the content up to `node`, then the character `chars` is in the
    /// middle of. With `short`, only counting characters written with the fewest bytes.
    pub fn reachable(&self, node: u32, chars: &Chars, short: bool, wanted: impl Fn(u32, u32) -> bool) -> bool {
        if node == NONE {
            return false;
        }
        if chars.state == PLAIN {
            let (lo, hi) = self.below[node as usize];
            return wanted(lo, hi);
        }
        let (start, end) = self.children(node);
        let all = &self.chars[start..end];
        chars.candidates().into_iter().any(|(lo, hi)| {
            let (from, to) = (start + all.partition_point(|c| *c < lo), start + all.partition_point(|c| *c <= hi));
            if from >= to {
                return false;
            }
            if short && chars.state < TAIL1 {
                return (from..to).any(|n| chars.may_be_short(self.chars[n]) && wanted(self.below[n].0, self.below[n].1));
            }
            wanted(self.below[from].0, self.below[to - 1].1)
        })
    }

    /// The first bytes of the characters that lead from `node` to a string, in ascending order and
    /// perhaps repeated.
    pub fn first_bytes(&self, node: u32) -> impl Iterator<Item = u8> + '_ {
        let (start, end) = if node == NONE { (0, 0) } else { self.children(node) };
        self.chars[start..end].iter().map(|c| char::from_u32(*c).expect("a character of a string").encode_utf8(&mut [0; 4]).as_bytes()[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads the inside of a string up to its quote, or the offset where it breaks.
    fn read(bytes: &[u8]) -> Result<(Vec<u32>, bool, usize), usize> {
        let (mut at, mut out, mut all_short) = (Chars::default(), vec![], true);
        for (i, b) in bytes.iter().enumerate() {
            match at.step(*b) {
                Turn::Broken => return Err(i),
                Turn::Closed => return Ok((out, all_short, i)),
                Turn::Partial => assert_ne!(at.state, PLAIN),
                Turn::Char { char, short } => {
                    assert_eq!(at.state, PLAIN);
                    out.push(char);
                    all_short &= short;
                }
            }
        }
        Err(bytes.len())
    }

    #[test]
    fn escapes_are_the_characters_they_stand_for() {
        for (text, want, short) in [
            (r#"abc""#, "abc", true),
            (r#"\"\\\b\f\n\r\t""#, "\"\\\u{8}\u{c}\n\r\t", true),
            (r#"\/""#, "/", false),
            (r#"\u0061""#, "a", false),
            (r#"\u0000\u001f\u000b""#, "\0\u{1f}\u{b}", true),
            (r#"\u001F""#, "\u{1f}", false),
            (r#"\u000a""#, "\n", false),
            (r#"\u00e9\u20AC\ud7ff\ue000""#, "é€\u{d7ff}\u{e000}", false),
            (r#"\ud83d\uDE00\udbff\udfff\ud800\udc00""#, "😀\u{10ffff}\u{10000}", false),
            ("é€😀\u{7f}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}\u{10ffff}\"", "é€😀\u{7f}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}\u{10ffff}", true),
        ] {
            assert_eq!(read(text.as_bytes()), Ok((want.chars().map(|c| c as u32).collect(), short, text.len() - 1)), "{text}");
        }
    }

    #[test]
    fn the_automaton_reads_utf8_as_the_standard_library_does() {
        // Every sequence of up to three bytes from the interesting ones, and four after F0 to F4.
        let edges = [
            0x20, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc1, 0xc2, 0xdf, 0xe0, 0xe1, 0xec, 0xed, 0xee, 0xef, 0xf0, 0xf1, 0xf3, 0xf4, 0xf5,
            0xff,
        ];
        let mut checked = 0;
        for a in edges {
            for b in edges {
                for c in edges {
                    for d in edges {
                        let bytes = [a, b, c, d, b'"'];
                        let want = std::str::from_utf8(&bytes[..4]).ok().map(|s| s.chars().map(|c| c as u32).collect::<Vec<_>>());
                        assert_eq!(read(&bytes).ok().map(|r| r.0), want, "{bytes:x?}");
                        checked += want.is_some() as u32;
                    }
                }
            }
        }
        assert!(checked > 100);
    }

    #[test]
    fn broken_strings_break_at_the_first_byte_that_cannot_follow() {
        for (text, at) in [
            (&b"a\nb\""[..], 1),
            (b"\x00\"", 0),
            (br#"\x""#, 1),
            (br#"\u00g0""#, 4),
            (br#"\udc00""#, 3),
            (br#"\ud800""#, 6),
            (br#"\ud800\n""#, 7),
            (br#"\ud800\u0041""#, 8),
            (br#"\ud800\ud800""#, 9),
            (b"\xc0\x80\"", 0),
            (b"\xed\xa0\x80\"", 1),
            (b"\xe0\x80\x80\"", 1),
            (b"\xf4\x90\x80\x80\"", 1),
            (b"\xf5\"", 0),
            (b"\xe2\x82\"", 2),
            (b"\x80\"", 0),
        ] {
            assert_eq!(read(text), Err(at), "{:?}", String::from_utf8_lossy(text));
        }
    }

    #[test]
    fn candidates_are_the_characters_that_can_follow() {
        // For each way to write a character, every proper prefix leaves the character a candidate;
        // and the candidates of a prefix are no more than the characters with that prefix.
        let samples: Vec<char> = ('\0'..='\u{3000}')
            .step_by(7)
            .chain("\"\\/\u{8}\n\u{d7ff}\u{e000}\u{ffff}\u{10000}\u{1f600}\u{3ffff}\u{40000}\u{fffff}\u{100000}\u{10ffff}".chars())
            .collect();
        let raw = |c: char| (c >= ' ' && c != '"' && c != '\\').then(|| c.to_string());
        let escaped = |c: char| c.encode_utf16(&mut [0; 2]).iter().map(|u| format!("\\u{u:04x}")).collect::<String>();
        let short = |c: char| {
            let text = serde_json::to_string(&c.to_string()).unwrap();
            text[1..text.len() - 1].to_string()
        };
        let mut prefixes = std::collections::BTreeSet::new();
        for c in &samples {
            for text in raw(*c).into_iter().chain([escaped(*c), escaped(*c).to_uppercase().replace("\\U", "\\u"), short(*c)]) {
                prefixes.extend((1..text.len()).map(|n| text.as_bytes()[..n].to_vec()));
            }
        }
        for prefix in &prefixes {
            let mut at = Chars::default();
            for b in prefix {
                assert!(!matches!(at.step(*b), Turn::Broken | Turn::Closed));
            }
            if at.state == PLAIN {
                continue;
            }
            let is_prefix = |text: &str| text.as_bytes().starts_with(prefix);
            for c in &samples {
                let candidate = at.candidates().iter().any(|(lo, hi)| (*lo..=*hi).contains(&(*c as u32)));
                let lower = escaped(*c);
                let upper_matches = lower.len() >= prefix.len() && lower.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix);
                let possible = raw(*c).is_some_and(|t| is_prefix(&t)) || upper_matches || is_prefix(&short(*c)) || prefix == b"\\";
                assert_eq!(candidate, possible, "{:?} after {:?}", c, String::from_utf8_lossy(prefix));
                // Digits in upper case are not in the shortest form, but only the last one tells.
                if !prefix.iter().any(u8::is_ascii_uppercase) {
                    assert_eq!(candidate && at.may_be_short(*c as u32), is_prefix(&short(*c)), "short {:?} after {:?}", c, String::from_utf8_lossy(prefix));
                }
            }
        }
    }

    #[test]
    fn the_trie_finds_every_string_and_no_other() {
        let long = "n".repeat(100);
        let mut list = vec!["", "a", "ab", "abc", "b", "name", "names", "né", "né€", "😀", "\"q\"", &long];
        list.sort();
        let s = Strings::new(&list);
        let walk = |text: &str| text.chars().fold(ROOT, |n, c| s.child(n, c as u32));
        for (rank, text) in list.iter().enumerate() {
            assert_eq!(s.rank(walk(text)), rank as u32, "{text}");
        }
        for text in ["nam", "namesx", "c", "é", "\""] {
            assert_eq!(s.rank(walk(text)), NONE, "{text}");
        }
        for text in ["", "a", "n", "na", "né", "x", &long[..36], &long[..37], &long[..38]] {
            let below: Vec<&str> = list.iter().filter_map(|t| t.strip_prefix(text)).collect();
            let ahead = below.iter().fold(0, |bits, rest| bits | 1u64 << rest.chars().count().min(63));
            assert_eq!(s.ahead(walk(text)), ahead, "{text}");
            let mut first: Vec<u8> = s.first_bytes(walk(text)).collect();
            first.dedup();
            let mut want: Vec<u8> = below.iter().filter_map(|rest| rest.bytes().next()).collect();
            want.sort();
            want.dedup();
            assert_eq!(first, want, "{text}");
        }
        let none = Strings::new(&[]);
        assert_eq!((none.ahead(ROOT), none.child(ROOT, 97), none.rank(ROOT), none.first_bytes(ROOT).count()), (0, NONE, NONE, 0));
    }

    #[test]
    fn a_partial_character_reaches_the_strings_that_have_it_next() {
        let mut list = vec!["é", "è", "€", "😀", "\n", "\u{1}", "\"", "/"];
        list.sort();
        let s = Strings::new(&list);
        let reached = |bytes: &[u8], short: bool| {
            let mut at = Chars::default();
            bytes.iter().for_each(|b| assert_eq!(at.step(*b), Turn::Partial));
            let found: Vec<&str> =
                (0..list.len() as u32).filter(|r| s.reachable(ROOT, &at, short, |lo, hi| (lo..hi).contains(r))).map(|r| list[r as usize]).collect();
            found
        };
        assert_eq!(reached(b"\xc3", false), ["è", "é"]);
        assert_eq!(reached(b"\xe2\x82", false), ["€"]);
        assert_eq!(reached(b"\xf0", false), ["😀"]);
        assert_eq!(reached(b"\\", false).len(), 8);
        assert_eq!(reached(b"\\", true), ["\u{1}", "\n", "\""]);
        assert_eq!(reached(b"\\u00", false), ["\u{1}", "\n", "\"", "/", "è", "é"]);
        assert_eq!(reached(b"\\u00", true), ["\u{1}"]);
        assert_eq!(reached(b"\\ud", false), ["😀"]);
        assert_eq!(reached(b"\\ud83d\\", false), ["😀"]);
        assert!(reached(b"\\ud83d\\", true).is_empty() && reached(b"\\ud9", false).is_empty() && reached(b"\\u1", false).is_empty());
    }
}

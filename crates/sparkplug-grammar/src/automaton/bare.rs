//! Arguments between tags, byte by byte (see [`crate::tags`]).
//!
//! The container is an object like any other: its threads, its members in their order and the names it
//! has had are those of [`super`]. Only what stands between them is different. A container among the
//! values is JSON, with the states of JSON. Every other value is read as all that it may be at once: as
//! a string, as a number and as one of the words of JSON, until the tag after it says that it is over.
//! That tag may be the beginning of more text just as well, as long as it is not complete.
use super::*;
use crate::number::Digits;
use crate::tags::{Kinds, Tags, CLOSE, END, OPEN, OPENED};

/// A place inside a value that stands bare, or before its first byte.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bare {
    pub chars: Chars,
    /// Of the text as a string, as in [`Text`].
    pub node: u32,
    pub room: u32,
    pub count: u32,
    pub all: u32,
    /// What the text is besides a string. When the tag after the value has begun, what the value is if
    /// the tag goes on to its end.
    value: Scalar,
    /// How many bytes of the tag after the value the text ends with.
    pub tag: u8,
    /// Whether the value may be over where that tag has begun.
    closes: bool,
    /// The tag after the value would take the last byte with it.
    swallowed: bool,
    pub kinds: Kinds,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Scalar {
    /// A string of so many characters, and the rank of the declared one that it is, or [`NONE`].
    String {
        rank: u32,
        count: u32,
    },
    Number(Num),
    /// The first bytes of one of [`WORDS`].
    Word {
        word: u8,
        read: u8,
    },
}

/// A text that is no number and no word, and is not over.
const TEXT: Scalar = Scalar::String { rank: NONE, count: 0 };

impl Scalar {
    /// Whether this is JSON as it stands, and so no string.
    fn is_json(&self) -> bool {
        match self {
            Scalar::String { .. } => false,
            Scalar::Number(n) => n.may_end(),
            Scalar::Word { word, read } => *read as usize == WORDS[*word as usize].0.len(),
        }
    }

    /// What it is with one more byte.
    fn then(self, b: u8, digits: &Digits) -> Scalar {
        match self {
            Scalar::Number(mut n) if b.is_ascii() => {
                if n.step(b, digits) {
                    return Scalar::Number(n);
                }
            }
            Scalar::Word { word, read } if WORDS[word as usize].0.get(read as usize) == Some(&b) => return Scalar::Word { word, read: read + 1 },
            _ => {}
        }
        TEXT
    }
}

impl Bare {
    /// Before the first byte of the value.
    pub fn is_fresh(&self) -> bool {
        self.count == 0 && self.chars.at_boundary()
    }

    /// Between two characters, and any other may follow.
    pub fn is_open(&self) -> bool {
        self.room > 1 && self.chars.at_boundary()
    }

    /// Whether the text may go on or end as a string that is not a declared one.
    fn is_free(&self) -> bool {
        // As much of a tag as there is belongs to the text here, so it is no number any more.
        let is_string = self.tag > 0 || !self.value.is_json();
        self.room > 1 || self.room == 1 && self.chars.at_boundary() && is_string && !self.swallowed
    }

    /// Whether this byte begins a container of JSON, and no string.
    pub fn opens(&self, b: u8) -> bool {
        let kind = match b {
            b'{' => crate::schema::OBJECT,
            b'[' => crate::schema::ARRAY,
            _ => return false,
        };
        self.is_fresh() && self.kinds.0 & kind != 0
    }

    /// Whether the text may still turn out to be a number or a word.
    pub fn may_be_json(&self) -> bool {
        self.is_fresh() && self.kinds != Kinds(STRING) || self.tag == 0 && !matches!(self.value, Scalar::String { .. })
    }

    /// The same place, with nothing but declared strings, numbers and words to become.
    pub fn without_room(&self) -> Bare {
        Bare { room: 0, ..*self }
    }
}

impl Text {
    /// Takes one byte of a name that stands in a tag as it is.
    pub fn step_bare(&mut self, b: u8, strings: &Strings) -> Turn {
        let turn = self.chars.step_bare(b);
        if let Turn::Char { char, .. } = turn {
            self.take(char, strings);
        }
        turn
    }
}

impl Grammar {
    fn between(&self) -> Tags {
        self.tags().expect("a grammar of arguments between tags")
    }

    /// What may come after a value and before the first one: another name, or the end.
    pub(super) fn next_tag(&self, heap: &[u32], c: &mut Cursor) -> bool {
        let level = self.level(heap, c.level);
        let left = self.left(c);
        let more = level.threads().any(|t| self.open(heap, t).iter().any(|w| *w != 0) || self.may_add(heap, t, left));
        let enough = level.threads().any(|t| !self.object_of(heap[t]).incomplete(self.open(heap, t)));
        c.at = At::Tag { could: (more as u8) << OPEN | (enough as u8) << END, read: 0, kinds: Kinds::default() };
        more || enough
    }

    /// A byte of the texts between names and values.
    pub(super) fn step_tag(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        let At::Tag { could, read, kinds } = &mut c.at else { return false };
        let texts = self.between().texts();
        for (i, text) in texts.iter().enumerate() {
            if *could >> i & 1 != 0 && text[*read as usize] != b {
                *could &= !(1 << i);
            }
        }
        *read += 1;
        if *could == 0 {
            return false;
        }
        // None of the texts that may stand in one place begins with another of them.
        let is_whole = |i: &usize| *could >> i & 1 != 0 && texts[*i].len() == *read as usize;
        let (whole, kinds) = ((0..texts.len()).find(is_whole), *kinds);
        match whole {
            None => true,
            Some(OPEN) => {
                let level = self.level(heap, c.level);
                let left = self.left(c);
                let free = level.threads().any(|t| self.may_add(heap, t, left));
                c.at = At::InTagName(Text::new(TRIE_ROOT, if free { NONE } else { 0 }));
                free || self.leads_to_declared(heap, c)
            }
            Some(OPENED) => {
                let (room, constants, _) = self.strings_expected(heap, c.level);
                let tag = self.between().begun() as u8;
                let node = if constants { TRIE_ROOT } else { NONE };
                c.at = At::Bare(Bare { chars: Chars::default(), node, room, count: 0, all: NONE, value: TEXT, tag, closes: false, swallowed: false, kinds });
                true
            }
            Some(CLOSE) => self.next_tag(heap, c),
            Some(_) => self.close_container(heap, c),
        }
    }

    /// A byte of a name in a tag.
    pub(super) fn step_tag_name(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        let (At::InTagName(text), Some(tagged)) = (&mut c.at, &self.tagged) else { return false };
        if text.chars.at_boundary() && b == tagged.tags.texts()[OPENED][0] {
            let text = *text;
            let declared = tagged.declared(self.strings.rank(text.node));
            // On the way to a declared name there may be a text that is read as yet another name.
            let is_name = (text.is_free() || declared.is_some()) && self.close_name(heap, c, &text);
            c.at = At::Tag { could: 1 << OPENED, read: 1, kinds: declared.unwrap_or(Kinds(tagged.other)) };
            return is_name;
        }
        match text.step_bare(b, &self.strings) {
            Turn::Broken | Turn::Closed => return false,
            Turn::Char { char, .. } if !tagged.tags.is_plain_in_name(char) => text.room = 0,
            _ => {}
        }
        text.is_free() || self.leads_to_declared(heap, c)
    }

    /// A byte of a value that stands bare.
    pub(super) fn step_bare(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        let At::Bare(bare) = &mut c.at else { return false };
        let (before, tags) = (*bare, self.between());
        if before.opens(b) {
            return self.open_container(heap, c, if b == b'{' { OBJECT } else { ARRAY });
        }
        match bare.chars.step_bare(b) {
            Turn::Broken | Turn::Closed => return false,
            Turn::Partial => {}
            Turn::Char { char, .. } => {
                bare.node = self.strings.child(bare.node, char);
                bare.count = bare.count.saturating_add(1);
                if bare.room != NONE {
                    bare.room = bare.room.saturating_sub(1);
                }
            }
        }
        let tag = tags.after_value();
        bare.swallowed = tags.swallows(b);
        if b == tag[0] {
            // The value may be what there was before this byte.
            let string = Scalar::String { rank: self.strings.rank(before.node), count: before.count };
            let value = if before.tag == 0 && before.value.is_json() { before.value } else { string };
            let closes = !before.swallowed && self.some_thread_passes(heap, c.level, |leaf| self.bare_accepted(leaf, &value));
            let At::Bare(bare) = &mut c.at else { return false };
            (bare.tag, bare.value, bare.closes) = (1, value, closes);
        } else if before.tag > 0 && b == tag[before.tag as usize] {
            bare.tag += 1;
            if bare.tag as usize == tag.len() {
                // It is, whatever else could have come of the text.
                let ends = before.closes && self.finish(heap, c, |_, leaf| self.bare_accepted(&self.leaves[leaf as usize], &before.value));
                c.at = At::Tag { could: 1 << CLOSE, read: tag.len() as u8, kinds: Kinds::default() };
                return ends;
            }
        } else {
            (bare.tag, bare.closes) = (0, false);
            bare.value = match () {
                _ if before.is_fresh() => self.first_of_bare(b, before.kinds),
                _ if before.tag == 0 => before.value.then(b, &self.digits),
                _ => TEXT,
            };
        }
        self.bare_goes_on(heap, c)
    }

    /// What a text that begins with this byte may be besides a string.
    fn first_of_bare(&self, b: u8, kinds: Kinds) -> Scalar {
        if let Some(n) = Num::first(b, &self.digits).filter(|_| kinds.0 & NUMBER != 0) {
            return Scalar::Number(n);
        }
        let word = WORDS.iter().position(|(text, kind)| text[0] == b && kinds.0 & kind != 0);
        word.map_or(TEXT, |word| Scalar::Word { word: word as u8, read: 1 })
    }

    /// Whether the text can still become a value that conforms, or is one that the tag may end.
    fn bare_goes_on(&self, heap: &mut [u32], c: &Cursor) -> bool {
        let At::Bare(bare) = &c.at else { return false };
        if bare.tag > 0 && bare.closes || bare.is_free() {
            return true;
        }
        let as_json = |leaf: &Leaf| match &bare.value {
            _ if bare.tag > 0 => false,
            Scalar::String { .. } => false,
            Scalar::Number(n) => !leaf.hopeless && self.number_reachable(leaf, n),
            Scalar::Word { word, .. } => leaf.literals & WORDS[*word as usize].1 != 0,
        };
        let as_string = |leaf: &Leaf| {
            let constant = |lo, hi| self.constant_within(leaf, lo, hi);
            !leaf.hopeless && self.strings.reachable(bare.node, &bare.chars, false, constant)
        };
        if bare.all == NONE {
            return self.expected(heap, c.level).any(|leaf| as_json(leaf) || as_string(leaf));
        }
        match self.leads_to_gathered(heap, c) {
            // No type is asked whether a text that is no JSON may be something else.
            Some(leads) => leads || bare.tag == 0 && !matches!(bare.value, Scalar::String { .. }) && self.expected(heap, c.level).any(as_json),
            None => {
                let mut asked = 0;
                let goes_on = self.expected(heap, c.level).any(|leaf| {
                    asked += 1;
                    as_json(leaf) || as_string(leaf)
                });
                have_asked(heap, bare.all, asked);
                goes_on
            }
        }
    }

    fn bare_accepted(&self, leaf: &Leaf, value: &Scalar) -> bool {
        match value {
            Scalar::String { rank, count } => self.string_accepted(leaf, *rank, *count, false),
            Scalar::Number(n) => self.number_accepted(leaf, n),
            Scalar::Word { word, .. } => leaf.literals & WORDS[*word as usize].1 != 0,
        }
    }

    /// Whether the value now being written, if it ends, conforms to what some thread expects.
    fn some_thread_passes(&self, heap: &[u32], level: u32, leaf_passes: impl Fn(&Leaf) -> bool) -> bool {
        self.nodes_expected(heap, level).any(|node| self.passes(node, |leaf| leaf_passes(&self.leaves[leaf as usize])))
    }

    /// Visits the bytes that may follow between tags, each once, and perhaps some that may not.
    pub(super) fn tag_candidates(&self, at: &At, visit: impl FnMut(u8) -> bool) -> bool {
        let mut set = [0u64; 4];
        let mut add = |b: u8| set[b as usize / 64] |= 1 << (b % 64);
        let texts = self.between().texts();
        match at {
            At::Tag { could, read, .. } => {
                texts.iter().enumerate().filter(|(i, _)| could >> i & 1 != 0).for_each(|(_, text)| add(text[*read as usize]));
            }
            At::InTagName(text) if text.chars.at_boundary() && !text.is_free() => {
                add(texts[OPENED][0]);
                self.strings.first_bytes(text.node).for_each(add);
            }
            At::Bare(bare) if bare.chars.at_boundary() && !bare.is_open() => {
                let tag = self.between().after_value();
                add(tag[0]);
                add(tag[bare.tag as usize]);
                self.strings.first_bytes(bare.node).for_each(&mut add);
                if bare.may_be_json() {
                    b"{[-+.0123456789eEnulfasetr".iter().for_each(|b| add(*b));
                }
            }
            // In the middle of a character.
            At::InTagName(Text { chars, .. }) | At::Bare(Bare { chars, .. }) if !chars.at_boundary() => (0x80..=0xbf).for_each(add),
            _ => set = [u64::MAX; 4],
        }
        (0..=255).filter(|b| set[*b as usize / 64] >> (b % 64) & 1 != 0).all(visit)
    }
}

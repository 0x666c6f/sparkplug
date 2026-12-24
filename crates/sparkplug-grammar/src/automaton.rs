//! The automaton: one byte at a time, all alternatives of the schema at once.
//!
//! The structure of JSON does not depend on the schema, so the alternatives share one stack of
//! open containers. What differs is kept per *thread*: at each level, the leaves that the open
//! container may still be, each with its member names left to use and the node that the value now
//! being written must conform to. Scalars need no threads: a string or a number has one state,
//! and what each leaf thinks of it follows from that.
//!
//! The levels live in a heap that is only appended to. A level that changes is written anew, so a
//! cursor and the length of the heap are the whole state: copying the cursor saves it, and
//! truncating the heap brings it back.
//!
//! The arguments of a call may also stand between tags instead of in braces: see [`bare`].
mod bare;

use crate::grammar::{any_within, has, insert, part, words_for, Array, Grammar, Leaf, Object, MAX_LEVEL};
use crate::number::Num;
use crate::options::Whitespace;
use crate::schema::{FALSE, NULL, NUMBER, STRING, TRUE};
use crate::tags::Kinds;
use crate::text::{Chars, Strings, Turn, ROOT as TRIE_ROOT};
use crate::NONE;
pub(crate) use bare::Bare;

/// Words of a level before its threads: the level around it, what it is, how many threads it has, for an
/// array the index of the item and for an object the last of its undeclared names, the words of a thread, and
/// how many nodes are [listed](Grammar::list_nodes) behind the threads. A thread is its leaf, the node of the
/// value now being written and, for an object, the names left to use. These are as many words as the largest
/// object of the level needs, so that all of its threads take the same.
const HEADER: usize = 6;
/// The word of a level that counts the nodes behind its threads.
const LISTED: usize = 5;
/// Changes from one node to another, among the threads of a level, that are not worth a list.
const FEW: usize = 8;
/// Words of [gathered](Grammar::gather) strings before the set: the rank of the first that it may have, the one
/// after the last, how many more types may be asked before the set is filled, or [`NONE`] if it is, how many
/// types there are, and whether their strings are counted in what may be asked.
const GATHERED: usize = 5;
const LEFT: usize = 2;
const MANY: usize = 3;
const COUNTED: usize = 4;
/// How many strings are put into a set in the time that one type is asked for one.
const PUT_PER_LOOK: usize = 8;
const ROOT: u32 = 0;
const ARRAY: u32 = 1;
const OBJECT: u32 = 2;
/// An object whose members stand between tags.
const TAGGED: u32 = 3;
/// Words of an undeclared name: the one before it, its hash and its length.
const NAME: usize = 4;

const WORDS: [(&[u8], u8); 3] = [(b"null", NULL), (b"false", FALSE), (b"true", TRUE)];

/// Where in the text a state is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum At {
    /// Before the value.
    Start,
    /// After `[`: an item or `]`.
    FirstItem,
    /// After a comma in an array.
    Item,
    /// After `{`: a name or `}`.
    FirstName,
    /// After a comma in an object.
    Name,
    /// After a name.
    Colon,
    /// After a colon.
    Member,
    /// After a value in a container.
    After,
    /// After the value.
    Done,
    /// After the end: nothing follows.
    Ended,
    InName(Text),
    InString(Text),
    InNumber(Num),
    InWord {
        word: u8,
        read: u8,
    },
    /// Between the names and values of arguments: `read` bytes of one of the [`Tags::texts`](crate::tags::Tags::texts),
    /// any of those in `could`. `kinds` are of the argument whose name is known.
    Tag {
        could: u8,
        read: u8,
        kinds: Kinds,
    },
    /// In the name of an argument in its tag.
    InTagName(Text),
    /// In the value of an argument, or before it.
    Bare(Bare),
}

/// A place inside a string or a name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Text {
    pub chars: Chars,
    /// Some character was written with an escape it does not need.
    pub odd: bool,
    /// How many bytes of [`Grammar::never`] it ends with.
    pub never: u8,
    /// The node of the trie of declared strings, or [`NONE`].
    pub node: u32,
    /// How many characters may follow if this is not a declared string, plus one; 0 if it must be
    /// a declared one, [`NONE`] if there is no limit.
    pub room: u32,
    /// Characters so far.
    pub count: u32,
    pub hash: u64,
    /// Where the declared strings that it may become are [gathered](Grammar::gather), or [`NONE`].
    pub all: u32,
}

impl Text {
    fn new(node: u32, room: u32) -> Text {
        Text { chars: Chars::default(), odd: false, never: 0, node, room, count: 0, hash: 0, all: NONE }
    }

    /// Takes one byte, and may then have to be a declared string.
    #[inline]
    pub fn step(&mut self, b: u8, strings: &Strings) -> Turn {
        let turn = self.chars.step(b);
        if let Turn::Char { char, short } = turn {
            self.take(char, strings);
            self.odd |= !short;
        }
        turn
    }

    #[inline]
    fn take(&mut self, char: u32, strings: &Strings) {
        self.node = strings.child(self.node, char);
        self.count = self.count.saturating_add(1);
        self.hash = mix(self.hash, char);
        if self.room != NONE {
            self.room = self.room.saturating_sub(1);
        }
    }

    /// Whether the text ends with all of `never` after this byte, of which no end is a beginning.
    fn completes(&mut self, b: u8, never: &[u8]) -> bool {
        self.never = if b == never[self.never as usize] { self.never + 1 } else { (b == never[0]) as u8 };
        self.never as usize == never.len()
    }

    /// Whether the text may go on as something else than a declared string.
    pub fn is_free(&self) -> bool {
        self.room > !self.chars.at_boundary() as u32
    }
}

/// A state, together with the heap.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cursor {
    pub at: At,
    pub level: u32,
    /// Open containers.
    pub depth: u16,
    /// Whitespace since the last other byte.
    pub space: u8,
}

#[derive(Clone, Copy)]
struct Level {
    at: usize,
    around: u32,
    kind: u32,
    threads: usize,
    last: u32,
    stride: usize,
    listed: usize,
}

impl Level {
    fn thread(&self, i: usize) -> usize {
        self.at + HEADER + i * self.stride
    }

    fn threads(self) -> impl Iterator<Item = usize> {
        (0..self.threads).map(move |i| self.thread(i))
    }

    /// The place of the nodes that are listed behind the threads.
    fn list(&self) -> std::ops::Range<usize> {
        let from = self.thread(self.threads);
        from..from + self.listed
    }

    /// The places of the nodes that the threads expect: those that are listed, or one per thread.
    fn nodes(self) -> impl Iterator<Item = usize> {
        let (first, step, n) = if self.listed > 0 { (self.list().start, 1, self.listed) } else { (self.thread(0) + 1, self.stride, self.threads) };
        (0..n).map(move |i| first + i * step)
    }

    /// The thread of a leaf of the container. The threads are in the order of their leaves.
    fn thread_of(&self, heap: &[u32], leaf: u32) -> Option<usize> {
        let (mut from, mut to) = (0, self.threads);
        while from < to {
            let middle = (from + to) / 2;
            if heap[self.thread(middle)] < leaf {
                from = middle + 1;
            } else {
                to = middle;
            }
        }
        (from < self.threads).then(|| self.thread(from)).filter(|t| heap[*t] == leaf)
    }
}

/// Puts the end of the heap in order, each of its words once.
fn each_once(heap: &mut Vec<u32>, from: usize) {
    heap[from..].sort_unstable();
    let mut end = from;
    for i in from..heap.len() {
        let word = heap[i];
        if end == from || heap[end - 1] != word {
            heap[end] = word;
            end += 1;
        }
    }
    heap.truncate(end);
}

/// Takes the types that have been asked one by one from those that may be before the set at `all` is filled.
fn have_asked(heap: &mut [u32], all: u32, types: u32) {
    let left = &mut heap[all as usize + LEFT];
    *left = left.saturating_sub(types);
}

fn mix(hash: u64, char: u32) -> u64 {
    let h = (hash ^ (char as u64 + 1)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ h >> 29
}

impl Grammar {
    /// The state before the first byte. The heap must be empty.
    pub(crate) fn start(&self, heap: &mut Vec<u32>) -> Cursor {
        heap.extend([NONE, ROOT, 1, 0, 2, 0, NONE, self.root]);
        let mut c = Cursor { at: At::Start, level: 0, depth: 0, space: 0 };
        if self.tagged.is_some() {
            let begins = self.open_container(heap, &mut c, TAGGED) && self.next_tag(heap, &mut c);
            debug_assert!(begins, "some object conforms");
        }
        c
    }

    /// Takes one byte. If it returns false, the byte cannot follow, the cursor is spoiled and the
    /// heap may have grown.
    pub(crate) fn step(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        match &mut c.at {
            At::InString(text) | At::InName(text) => match text.step(b, &self.strings) {
                Turn::Broken => false,
                Turn::Closed => {
                    let text = *text;
                    self.close_text(heap, c, &text)
                }
                _ if !self.never.is_empty() && text.completes(b, self.never) => false,
                _ => text.is_free() || self.leads_to_declared(heap, c),
            },
            At::InNumber(n) => {
                if n.step(b, &self.digits) {
                    return n.is_free() || self.expected(heap, c.level).any(|leaf| !leaf.hopeless && self.number_reachable(leaf, n));
                }
                // The byte is not of the number, so the number has ended.
                self.end_number(heap, c) && self.structure(heap, c, b)
            }
            At::InWord { word, read } => {
                let (text, literal) = WORDS[*word as usize];
                if text[*read as usize] != b {
                    return false;
                }
                *read += 1;
                (*read as usize) < text.len() || self.finish(heap, c, |_, leaf| self.leaves[leaf as usize].literals & literal != 0)
            }
            At::Tag { .. } => self.step_tag(heap, c, b),
            At::InTagName(_) => self.step_tag_name(heap, c, b),
            At::Bare(_) => self.step_bare(heap, c, b),
            _ => self.structure(heap, c, b),
        }
    }

    /// Whether the text may end here.
    pub(crate) fn can_end(&self, heap: &mut Vec<u32>, c: &Cursor) -> bool {
        match c.at {
            At::Done => true,
            At::InNumber(_) if c.depth == 0 => {
                let len = heap.len();
                let ended = self.end_number(heap, &mut c.clone());
                heap.truncate(len);
                ended
            }
            _ => false,
        }
    }

    /// The whitespace that may stand here, least and most.
    fn space(&self, at: &At) -> (u8, u8) {
        match self.options.whitespace {
            // The last tag is the end of a call.
            _ if *at == At::Done && self.tagged.is_some() => (0, 0),
            Whitespace::Any => (0, u8::MAX),
            Whitespace::AtMost(n) => (0, n),
            Whitespace::Spaced if matches!(at, At::Item | At::Name | At::Member) => (1, 1),
            Whitespace::Spaced | Whitespace::Compact => (0, 0),
        }
    }

    /// A byte between the tokens of JSON, or the first of one.
    fn structure(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        let (least, most) = self.space(&c.at);
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            let any = self.options.whitespace == Whitespace::Any && most > 0;
            let allowed = c.at != At::Ended && (any || c.space < most && (b == b' ' || self.options.whitespace != Whitespace::Spaced));
            c.space = c.space.saturating_add(1);
            return allowed;
        }
        if c.space < least {
            return false;
        }
        c.space = 0;
        match (c.at, b) {
            (At::FirstItem, b']') => self.close_container(heap, c),
            (At::Start | At::FirstItem | At::Item | At::Member, _) => self.begin_value(heap, c, b),
            (At::FirstName, b'}') => self.close_container(heap, c),
            (At::FirstName | At::Name, b'"') => {
                let level = self.level(heap, c.level);
                let left = self.left(c);
                let free = level.threads().any(|t| self.may_add(heap, t, left));
                c.at = At::InName(Text::new(TRIE_ROOT, if free { NONE } else { 0 }));
                free || self.leads_to_declared(heap, c)
            }
            (At::Colon, b':') => {
                c.at = At::Member;
                true
            }
            (At::After, b',') => self.comma(heap, c),
            (At::After, b']' | b'}') => {
                let closes = if b == b']' { ARRAY } else { OBJECT };
                self.level(heap, c.level).kind == closes && self.close_container(heap, c)
            }
            _ => false,
        }
    }

    fn level(&self, heap: &[u32], at: u32) -> Level {
        let words = &heap[at as usize..at as usize + HEADER];
        let (threads, stride, listed) = (words[2] as usize, words[4] as usize, words[LISTED] as usize);
        Level { at: at as usize, around: words[0], kind: words[1], threads, last: words[3], stride, listed }
    }

    /// Levels of containers that a value written now may add.
    fn left(&self, c: &Cursor) -> u32 {
        (self.options.max_depth - c.depth) as u32
    }

    fn height(&self, node: u32) -> u32 {
        if node == NONE {
            NONE
        } else {
            self.nodes[node as usize].height
        }
    }

    fn array_of(&self, leaf: u32) -> &Array {
        &self.arrays[self.leaves[leaf as usize].array as usize]
    }

    fn object_of(&self, leaf: u32) -> &Object {
        &self.objects[self.leaves[leaf as usize].object as usize]
    }

    /// The names that the thread at `t` may still use.
    fn open<'h>(&self, heap: &'h [u32], t: usize) -> &'h [u32] {
        &heap[t + 2..t + 2 + self.object_of(heap[t]).open.len()]
    }

    /// The nodes that the value now being written may conform to. Threads that expect the same often
    /// follow each other, and then it comes once; where they do not, the nodes are [listed](Self::list_nodes).
    fn nodes_expected<'h>(&'h self, heap: &'h [u32], level: u32) -> impl Iterator<Item = u32> + 'h {
        let mut last = NONE;
        let nodes = self.level(heap, level).nodes().map(|at| heap[at]);
        nodes.filter(move |node| *node != NONE && std::mem::replace(&mut last, *node) != *node)
    }

    /// The leaves that the value now being written may be.
    fn expected<'h>(&'h self, heap: &'h [u32], level: u32) -> impl Iterator<Item = &'h Leaf> {
        self.nodes_expected(heap, level).flat_map(|node| part(&self.leaves, self.nodes[node as usize].leaves))
    }

    /// Ends a new level with the nodes that its threads expect, in order and each once, if some come again
    /// and again among many threads. Every byte of the value asks what all of them allow, and a node can have as
    /// many leaves as there are threads: asked once per thread they would take the time of both multiplied.
    fn list_nodes(&self, heap: &mut Vec<u32>, at: usize) {
        let level = self.level(heap, at as u32);
        if level.threads <= FEW {
            return;
        }
        let from = heap.len();
        let mut last = NONE;
        for t in level.threads() {
            let node = heap[t + 1];
            if node != NONE && std::mem::replace(&mut last, node) != node {
                heap.push(node);
            }
        }
        let changes = heap.len() - from;
        if changes > FEW {
            each_once(heap, from);
        }
        if heap.len() - from < changes {
            heap[at + LISTED] = (heap.len() - from) as u32;
        } else {
            heap.truncate(from);
        }
    }

    fn begin_value(&self, heap: &mut Vec<u32>, c: &mut Cursor, b: u8) -> bool {
        match b {
            b'"' => {
                let (room, constants, hopeful) = self.strings_expected(heap, c.level);
                c.at = At::InString(Text::new(if constants { TRIE_ROOT } else { NONE }, room));
                room > 0 || hopeful
            }
            b'{' => self.open_container(heap, c, OBJECT),
            b'[' => self.open_container(heap, c, ARRAY),
            b'-' | b'0'..=b'9' => {
                let Some(mut n) = Num::first(b, &self.digits) else { return false };
                n.set_free(|negative| {
                    let mut free = 0;
                    self.expected(heap, c.level).for_each(|leaf| {
                        if !leaf.hopeless {
                            free |= part(&self.intervals, leaf.intervals).iter().fold(0, |free, i| free | i.free(negative, leaf.plain));
                        }
                    });
                    free
                });
                c.at = At::InNumber(n);
                self.expected(heap, c.level).any(|leaf| !leaf.hopeless && self.number_reachable(leaf, &n))
            }
            _ => {
                let Some(word) = WORDS.iter().position(|(text, _)| text[0] == b) else { return false };
                c.at = At::InWord { word: word as u8, read: 1 };
                self.expected(heap, c.level).any(|leaf| leaf.literals & WORDS[word].1 != 0)
            }
        }
    }

    /// What the value now being written may be as a string: the [room](Text::room) that it has at its
    /// beginning, whether there are declared ones, and whether to go on to one of these is of use.
    fn strings_expected(&self, heap: &[u32], level: u32) -> (u32, bool, bool) {
        let (mut room, mut constants, mut hopeful) = (0, false, false);
        self.expected(heap, level).for_each(|leaf| {
            let has_constants = leaf.constants.0 < leaf.constants.1;
            constants |= has_constants;
            if !leaf.hopeless {
                // The last range of lengths reaches the farthest.
                room = room.max(part(&self.lengths, leaf.lengths).last().map_or(0, |(_, most)| most.saturating_add(1)));
                hopeful |= has_constants;
            }
        });
        (room, constants, hopeful)
    }

    /// Whether some string or name that a leaf or a thread declares begins with the text so far.
    fn leads_to_declared(&self, heap: &mut [u32], c: &Cursor) -> bool {
        let (At::InString(text) | At::InName(text) | At::InTagName(text)) = &c.at else { return false };
        if text.node == NONE {
            return false;
        }
        if text.all != NONE {
            return self.leads_to_one_of_many(heap, c, text);
        }
        if let At::InName(_) | At::InTagName(_) = c.at {
            return self.level(heap, c.level).threads().any(|t| self.thread_leads(heap, t, text));
        }
        self.expected(heap, c.level).any(|leaf| self.leaf_leads(leaf, text))
    }

    /// The same where the strings are [gathered](Self::gather), or will be when the types have been asked for long enough.
    #[inline(never)]
    fn leads_to_one_of_many(&self, heap: &mut [u32], c: &Cursor, text: &Text) -> bool {
        if let Some(leads) = self.leads_to_gathered(heap, c) {
            return leads;
        }
        // The first that has one is enough, and often that is the first of all.
        let mut asked = 0;
        let leads = if let At::InName(_) | At::InTagName(_) = c.at {
            self.level(heap, c.level).threads().any(|t| {
                asked += 1;
                self.thread_leads(heap, t, text)
            })
        } else {
            self.expected(heap, c.level).any(|leaf| {
                asked += 1;
                self.leaf_leads(leaf, text)
            })
        };
        have_asked(heap, text.all, asked);
        leads
    }

    /// Whether a name that the thread at `t` may still use begins with the text.
    #[inline]
    fn thread_leads(&self, heap: &[u32], t: usize, text: &Text) -> bool {
        let (object, open) = (self.object_of(heap[t]), self.open(heap, t));
        let within = |lo, hi| object.open_within(open, lo, hi);
        !(object.needed && text.odd) && self.strings.reachable(text.node, &text.chars, object.needed, within)
    }

    /// Whether a string constant of the leaf begins with the text.
    #[inline]
    fn leaf_leads(&self, leaf: &Leaf, text: &Text) -> bool {
        let constant = |lo, hi| self.constant_within(leaf, lo, hi);
        !leaf.hopeless && !(leaf.needed && text.odd) && self.strings.reachable(text.node, &text.chars, leaf.needed, constant)
    }

    /// The same place, for somebody who asks of thousands of texts whether some declared string begins with them.
    /// To look through all types of a union for each of the texts would take the time of both multiplied. So the
    /// strings that may come are put together in a set, from all leaves or threads. There is room made for it here,
    /// at the end of the heap. It is filled when to ask the types has taken as long as that will: a type that has
    /// such a string is often the first, and then nothing is gained by a set.
    ///
    /// The cursor that is returned knows the set, and so does every one that comes of it within the same text. They
    /// are of no use once the heap is shorter than it is after this. A [few](FEW) types are asked one by one as before.
    pub(crate) fn gather(&self, heap: &mut Vec<u32>, mut c: Cursor) -> Cursor {
        let is_name = matches!(c.at, At::InName(_) | At::InTagName(_));
        let (node, all) = match &mut c.at {
            At::InString(text) | At::InName(text) | At::InTagName(text) => (text.node, &mut text.all),
            At::Bare(bare) => (bare.node, &mut bare.all),
            _ => return c,
        };
        if node == NONE || *all != NONE {
            return c;
        }
        let many = if is_name { self.level(heap, c.level).threads } else { self.expected(heap, c.level).count() };
        if many > FEW {
            *all = heap.len() as u32;
            let (first, end) = self.strings.below(node);
            // To go through the types for the set takes about as long as to ask each of them once, and they may
            // be asked once more when that is left. What their strings add is counted when it has come so far.
            heap.extend([first, end, 2 * many as u32, many as u32, 0]);
            heap.resize(heap.len() + 2 * words_for(end - first), 0);
        }
        c
    }

    /// Whether one of the strings that are [gathered](Self::gather) begins with the text so far. `None` if they are
    /// not, or not yet: then the types are to be asked, and [how many](have_asked) of them were is to be said.
    fn leads_to_gathered(&self, heap: &mut [u32], c: &Cursor) -> Option<bool> {
        let (all, node, chars, odd) = match &c.at {
            At::InString(text) | At::InName(text) | At::InTagName(text) => (text.all as usize, text.node, &text.chars, text.odd),
            At::Bare(bare) => (bare.all as usize, bare.node, &bare.chars, false),
            _ => return None,
        };
        if all == NONE as usize {
            return None;
        }
        if node == NONE {
            return Some(false);
        }
        if heap[all + LEFT] != NONE {
            // What it takes at most to ask them all: in the middle of an escape, about every character that it may be.
            let every = if chars.at_boundary() { 1 } else { self.strings.branches(node).max(1) };
            let all_once = heap[all + MANY].saturating_mul(every);
            if all_once > heap[all + LEFT] && heap[all + COUNTED] == 0 {
                let declared: usize = if let At::InName(_) | At::InTagName(_) = c.at {
                    self.level(heap, c.level).threads().map(|t| self.object_of(heap[t]).names.len()).sum()
                } else {
                    self.expected(heap, c.level).map(|leaf| part(&self.constants, leaf.constants).len()).sum()
                };
                heap[all + LEFT] = heap[all + LEFT].saturating_add((declared / PUT_PER_LOOK) as u32).min(NONE - 1);
                heap[all + COUNTED] = 1;
            }
            if all_once <= heap[all + LEFT] {
                return None;
            }
            self.put_together(heap, c, all);
        }
        let (first, end) = (heap[all], heap[all + 1]);
        let (any, needed) = heap[all + GATHERED..][..2 * words_for(end - first)].split_at(words_for(end - first));
        let reachable = |set: &[u32], needed| self.strings.reachable(node, chars, needed, |lo, hi| any_within(set, lo - first, hi - first));
        Some(reachable(any, false) || !odd && reachable(needed, true))
    }

    /// Fills the set at `all` for which there is [room](Self::gather).
    fn put_together(&self, heap: &mut [u32], c: &Cursor, all: usize) {
        let (heap, set) = heap.split_at_mut(all);
        let (first, end) = (set[0], set[1]);
        set[LEFT] = NONE;
        // Those that may be written with any escapes, and those that may have only the ones they need.
        let (any, needed) = set[GATHERED..][..2 * words_for(end - first)].split_at_mut(words_for(end - first));
        if let At::InName(_) | At::InTagName(_) = c.at {
            for t in self.level(heap, c.level).threads() {
                let (object, open) = (self.object_of(heap[t]), self.open(heap, t));
                let set = if object.needed { &mut *needed } else { &mut *any };
                object.within(first, end).filter(|i| has(open, *i)).for_each(|i| insert(set, (object.names[i] - first) as usize));
            }
            return;
        }
        for leaf in self.expected(heap, c.level).filter(|leaf| !leaf.hopeless) {
            let set = if leaf.needed { &mut *needed } else { &mut *any };
            self.constants_within(leaf, first, end).for_each(|rank| insert(set, (rank - first) as usize));
        }
    }

    /// The quote after a string or a name.
    pub(crate) fn close_text(&self, heap: &mut Vec<u32>, c: &mut Cursor, text: &Text) -> bool {
        let rank = self.strings.rank(text.node);
        if rank == NONE && text.room == 0 {
            // It had to be a declared one.
            return false;
        }
        if let At::InName(_) = c.at {
            return self.close_name(heap, c, text);
        }
        self.finish(heap, c, |_, leaf| self.string_accepted(&self.leaves[leaf as usize], rank, text.count, text.odd))
    }

    fn end_number(&self, heap: &mut Vec<u32>, c: &mut Cursor) -> bool {
        let At::InNumber(n) = c.at else { return false };
        n.may_end() && self.finish(heap, c, |_, leaf| self.number_accepted(&self.leaves[leaf as usize], &n))
    }

    /// The value ends: keeps the threads for which it conforms.
    fn finish(&self, heap: &mut Vec<u32>, c: &mut Cursor, leaf_passes: impl Fn(&[u32], u32) -> bool) -> bool {
        let level = self.level(heap, c.level);
        let before = heap.len();
        let mut kept = 0;
        if level.threads == 1 {
            kept = self.passes(heap[level.thread(0) + 1], |leaf| leaf_passes(heap, leaf)) as usize;
        } else {
            // What becomes of the nodes that are listed, in their order.
            for i in level.list() {
                let passes = self.passes(heap[i], |leaf| leaf_passes(heap, leaf));
                heap.push(passes as u32);
            }
            let at = heap.len();
            heap.extend_from_within(level.at..level.at + HEADER);
            let mut last = (NONE, false);
            for t in level.threads() {
                let node = heap[t + 1];
                if node != last.0 {
                    let passes = match heap[level.list()].binary_search(&node) {
                        Ok(i) => heap[before + i] != 0,
                        Err(_) => self.passes(node, |leaf| leaf_passes(heap, leaf)),
                    };
                    last = (node, passes);
                }
                if last.1 {
                    heap.extend_from_within(t..t + level.stride);
                    kept += 1;
                }
            }
            if kept == level.threads {
                heap.truncate(before);
            } else {
                // No value is being written now, so no node needs to be listed.
                (heap[at + 2], heap[at + LISTED]) = (kept as u32, 0);
                c.level = at as u32;
            }
        }
        c.at = match level.kind {
            ROOT => At::Done,
            TAGGED => At::Tag { could: 1 << crate::tags::CLOSE, read: 0, kinds: Kinds::default() },
            _ => At::After,
        };
        kept > 0
    }

    fn open_container(&self, heap: &mut Vec<u32>, c: &mut Cursor, kind: u32) -> bool {
        let level = self.level(heap, c.level);
        let left = self.left(c);
        // What the threads expect, in order and each once: two that expect the same share what
        // becomes of it. The leaves of nodes in order are in order.
        let nodes = heap.len();
        for i in level.nodes() {
            if heap[i] != NONE {
                heap.push(heap[i]);
            }
        }
        each_once(heap, nodes);
        let at = heap.len();
        let name_words = if kind == ARRAY { 0 } else { heap[nodes..].iter().map(|node| self.nodes[*node as usize].name_words).max().unwrap_or(0) };
        heap.extend([c.level, kind, 0, if kind == ARRAY { 0 } else { NONE }, 2 + name_words, 0]);
        let mut threads = 0;
        for i in nodes..at {
            let (from, to) = self.nodes[heap[i] as usize].leaves;
            for id in from..to {
                let leaf = &self.leaves[id as usize];
                if kind == ARRAY && leaf.array != NONE {
                    let array = &self.arrays[leaf.array as usize];
                    if array.height <= left {
                        heap.extend([id, self.item(array, 0, left - 1)]);
                        threads += 1;
                    }
                } else if kind != ARRAY && leaf.object != NONE {
                    let object = &self.objects[leaf.object as usize];
                    if object.height <= left {
                        heap.extend([id, NONE]);
                        self.push_open(heap, object, None, left - 1, name_words as usize);
                        threads += 1;
                    }
                }
                if heap.len() - at > MAX_LEVEL + HEADER {
                    return false;
                }
            }
        }
        heap[at + 2] = threads;
        if kind == ARRAY {
            self.list_nodes(heap, at);
        }
        c.at = if kind == ARRAY { At::FirstItem } else { At::FirstName };
        c.level = at as u32;
        // A container that nothing opens, for want of a level, is refused below: at the deepest nesting that the
        // options have a number for, it is not one level more.
        c.depth = c.depth.saturating_add(1);
        threads > 0
    }

    /// Appends the names that an object may begin with, or that may come after the one at a place
    /// in the order of the schema, as so many words.
    fn push_open(&self, heap: &mut Vec<u32>, object: &Object, after: Option<usize>, left: u32, words: usize) {
        let at = heap.len();
        if after.is_none() && object.tallest <= left {
            heap.extend_from_slice(&object.open);
            heap.resize(at + words, 0);
        } else {
            heap.resize(at + words, 0);
            object.open_from(after.map_or(0, |place| place + 1), left, &|node| self.height(node), &mut heap[at..]);
        }
    }

    /// The node of the item at `index`, or [`NONE`] if there can be none.
    fn item(&self, array: &Array, index: u32, left: u32) -> u32 {
        if index >= array.most {
            return NONE;
        }
        let node = array.prefix.get(index as usize).copied().unwrap_or(array.rest);
        if self.height(node) <= left {
            node
        } else {
            NONE
        }
    }

    /// Whether the thread at `t` may use a name it does not declare.
    fn may_add(&self, heap: &[u32], t: usize, left: u32) -> bool {
        let object = self.object_of(heap[t]);
        object.extra != NONE && self.height(object.extra) <= left && !(object.ordered && object.incomplete(self.open(heap, t)))
    }

    fn comma(&self, heap: &mut Vec<u32>, c: &mut Cursor) -> bool {
        let level = self.level(heap, c.level);
        let left = self.left(c);
        if level.kind == OBJECT {
            c.at = At::Name;
            return level.threads().any(|t| self.open(heap, t).iter().any(|w| *w != 0) || self.may_add(heap, t, left));
        }
        c.at = At::Item;
        let at = heap.len();
        let index = level.last + 1;
        heap.extend([level.around, ARRAY, 0, index, level.stride as u32, 0]);
        let mut threads = 0;
        for t in level.threads() {
            let leaf = heap[t];
            let node = self.item(self.array_of(leaf), index, left);
            if node != NONE {
                heap.extend([leaf, node]);
                threads += 1;
            }
        }
        heap[at + 2] = threads;
        self.list_nodes(heap, at);
        c.level = at as u32;
        threads > 0
    }

    /// The bracket or brace after a container: its value conforms to the leaves of the threads
    /// that lack nothing.
    fn close_container(&self, heap: &mut Vec<u32>, c: &mut Cursor) -> bool {
        let inner = self.level(heap, c.level);
        let items = if c.at == At::After { inner.last.wrapping_add(1) } else { 0 };
        let complete = |heap: &[u32], t: usize| {
            if inner.kind == ARRAY {
                self.array_of(heap[t]).least <= items
            } else {
                !self.object_of(heap[t]).incomplete(self.open(heap, t))
            }
        };
        c.level = inner.around;
        c.depth -= 1;
        self.finish(heap, c, |heap, leaf| inner.thread_of(heap, leaf).is_some_and(|t| complete(heap, t)))
    }

    /// The quote after a name. Every thread takes it as the name it declares or as one it does not,
    /// and names are unique: a declared one is no longer open, the others are remembered.
    fn close_name(&self, heap: &mut Vec<u32>, c: &mut Cursor, text: &Text) -> bool {
        let level = self.level(heap, c.level);
        let left = self.left(c);
        let rank = self.strings.rank(text.node);
        let adds = |heap: &[u32], t: usize| self.object_of(heap[t]).find(rank).is_none() && self.may_add(heap, t, left);
        let mut names = level.last;
        let new = level.threads().any(|t| adds(heap, t)) && !self.seen(heap, names, text);
        if new {
            names = heap.len() as u32;
            heap.extend([level.last, text.hash as u32, (text.hash >> 32) as u32, text.count]);
        }
        let at = heap.len();
        heap.extend([level.around, level.kind, 0, names, level.stride as u32, 0]);
        let mut threads = 0;
        for t in level.threads() {
            let leaf = heap[t];
            let object = self.object_of(leaf);
            let open = t + 2..t + level.stride;
            if let Some(i) = object.find(rank) {
                if !has(&heap[open.clone()], i) || object.needed && text.odd {
                    continue;
                }
                heap.extend([leaf, object.nodes[i]]);
                if object.ordered {
                    self.push_open(heap, object, Some(object.place[i] as usize), left, open.len());
                } else {
                    let copy = heap.len();
                    heap.extend_from_within(open);
                    heap[copy + i / 32] &= !(1 << (i % 32));
                }
            } else if new && self.may_add(heap, t, left) {
                heap.extend([leaf, object.extra]);
                if object.ordered {
                    // Undeclared names are the last.
                    heap.resize(heap.len() + open.len(), 0);
                } else {
                    heap.extend_from_within(open);
                }
            } else {
                continue;
            }
            threads += 1;
        }
        heap[at + 2] = threads;
        self.list_nodes(heap, at);
        c.level = at as u32;
        c.at = At::Colon;
        threads > 0
    }

    /// The number of characters after which the text, if it ends there, may be one that the state
    /// tells from others: a declared string, or a name the object already has. Bit n is for n more
    /// characters, and bit 63 also for more than that.
    pub(crate) fn known_ahead(&self, heap: &[u32], c: &Cursor, text: &Text) -> u64 {
        let mut ahead = self.strings.ahead(text.node);
        if let At::InName(_) = c.at {
            let names = undeclared(heap, self.level(heap, c.level).last);
            ahead |= names.filter_map(|name| name[3].checked_sub(text.count)).fold(0, |bits, n| bits | 1 << n.min(63));
        }
        ahead
    }

    /// Whether the text, if it ends here, is one that the state tells from others.
    pub(crate) fn is_known(&self, heap: &[u32], c: &Cursor, text: &Text) -> bool {
        self.strings.rank(text.node) != NONE || matches!(c.at, At::InName(_) | At::InTagName(_)) && self.seen(heap, self.level(heap, c.level).last, text)
    }

    /// Whether it may be one, by what [`sort_names`](Self::sort_names) has made of the names of the object.
    pub(crate) fn may_be_known(&self, text: &Text, names: &[u32]) -> bool {
        self.strings.rank(text.node) != NONE || names.binary_search(&(text.hash as u32)).is_ok()
    }

    /// Puts half of the hash of each undeclared name that the object has at the end of the heap, in order.
    pub(crate) fn sort_names(&self, heap: &mut Vec<u32>, c: &Cursor) {
        if let At::InName(_) = c.at {
            let (from, mut at) = (heap.len(), self.level(heap, c.level).last);
            while at != NONE {
                heap.push(heap[at as usize + 1]);
                at = heap[at as usize];
            }
            heap[from..].sort_unstable();
        }
    }

    /// The text of `c`, a string or a name, when it has ended after `more` characters as one that
    /// the state does not tell from others.
    pub(crate) fn unknown(&self, c: &Cursor, text: &Text, more: u32) -> Text {
        // No name has so many characters, so this one is not one of those before it.
        let count = if let At::InName(_) | At::InTagName(_) = c.at { u32::MAX } else { text.count.saturating_add(more) };
        Text { chars: Chars::default(), node: NONE, count, hash: 0, ..*text }
    }

    /// Splits sets of numbers of characters, given as bits, until a string that is not a declared
    /// one ends in the same state after any number of a set.
    pub(crate) fn split_by_length(&self, heap: &[u32], c: &Cursor, text: &Text, sets: &mut [u64; 64], len: &mut usize) {
        if let At::InName(_) = c.at {
            return;
        }
        self.expected(heap, c.level).for_each(|leaf| {
            let mut passing = 0u64;
            for (least, most) in part(&self.lengths, leaf.lengths) {
                let (from, to) = (least.saturating_sub(text.count), most.checked_sub(text.count).map(|n| n.min(63)));
                if let Some(to) = to.filter(|to| from <= *to) {
                    passing |= u64::MAX << from & u64::MAX >> (63 - to);
                }
            }
            for i in 0..*len {
                let (inside, outside) = (sets[i] & passing, sets[i] & !passing);
                if inside != 0 && outside != 0 {
                    (sets[i], sets[*len]) = (inside, outside);
                    *len += 1;
                }
            }
        });
    }

    /// Visits every byte that may follow, each once, and perhaps some that may not, as long as
    /// `visit` returns true. Of text that need not be declared this is every byte.
    pub(crate) fn candidates(&self, at: &At, mut visit: impl FnMut(u8) -> bool) -> bool {
        match at {
            At::InString(text) | At::InName(text) if text.chars.at_boundary() && !text.is_free() => {
                let mut last = b'"';
                visit(b'"')
                    && visit(b'\\')
                    && self.strings.first_bytes(text.node).all(|b| {
                        // The others are only written with an escape.
                        let new = b != last && b >= b' ' && b != b'"' && b != b'\\';
                        last = b;
                        !new || visit(b)
                    })
            }
            At::InString(_) | At::InName(_) => (0..=255).all(visit),
            At::Tag { .. } | At::InTagName(_) | At::Bare(_) => self.tag_candidates(at, visit),
            _ => b" \t\n\r\"{}[],:-+.0123456789nulfasetrE".iter().all(|b| visit(*b)),
        }
    }

    /// The only byte that may follow, if there is no other and the text cannot end here.
    ///
    /// Every byte that could follow is tried, and each asks all types of a union: the cursor is given what
    /// [gathers](Self::gather) their strings, for this byte and those after it. It needs the heap as long as it is now.
    pub(crate) fn only_byte(&self, heap: &mut Vec<u32>, c: &mut Cursor) -> Option<u8> {
        let is_open = match &c.at {
            At::InString(text) | At::InName(text) | At::InTagName(text) => text.chars.at_boundary() && text.room > 1,
            At::Bare(bare) => bare.is_open(),
            _ => false,
        };
        if is_open {
            // Any letter may follow.
            return None;
        }
        *c = self.gather(heap, *c);
        let c = &*c;
        let mut only = None;
        let single = self.candidates(&c.at, |b| {
            let len = heap.len();
            let follows = self.step(heap, &mut c.clone(), b);
            heap.truncate(len);
            let second = follows && only.is_some();
            only = if follows { Some(b) } else { only };
            !second
        });
        only.filter(|_| single && !self.can_end(heap, c))
    }

    /// Drops from the heap everything that is not part of the state.
    ///
    /// A level is always written after the level around it and after its own names, so the live
    /// parts, taken from the outermost level inwards, only ever move down.
    pub(crate) fn compact(&self, heap: &mut Vec<u32>, c: &mut Cursor) {
        // Turns the links around: each level now names the one inside it.
        let (mut inside, mut at) = (NONE, c.level);
        while at != NONE {
            let around = std::mem::replace(&mut heap[at as usize], inside);
            (inside, at) = (at, around);
        }
        let (mut at, mut around, mut end) = (inside, NONE, 0);
        while at != NONE {
            let level = self.level(heap, at);
            let next = level.around;
            let mut names = level.last;
            if level.kind >= OBJECT {
                // The same for the names of the level, of which the first comes first.
                let (mut later, mut name) = (NONE, level.last);
                while name != NONE {
                    let earlier = std::mem::replace(&mut heap[name as usize], later);
                    (later, name) = (name, earlier);
                }
                (name, names) = (later, NONE);
                while name != NONE {
                    let later = std::mem::replace(&mut heap[name as usize], names);
                    heap.copy_within(name as usize..name as usize + NAME, end);
                    (names, name) = (end as u32, later);
                    end += NAME;
                }
            }
            let len = level.list().end - level.at;
            heap.copy_within(at as usize..at as usize + len, end);
            heap[end] = around;
            heap[end + 3] = names;
            (around, at) = (end as u32, next);
            end += len;
        }
        heap.truncate(end);
        c.level = around;
    }

    /// Whether the object already has this undeclared name.
    fn seen(&self, heap: &[u32], names: u32, text: &Text) -> bool {
        undeclared(heap, names).any(|name| name[1] == text.hash as u32 && name[2] == (text.hash >> 32) as u32 && name[3] == text.count)
    }
}

/// The undeclared names of an object, the last first.
fn undeclared(heap: &[u32], last: u32) -> impl Iterator<Item = &[u32]> {
    let name = move |at: u32| (at != NONE).then(|| &heap[at as usize..at as usize + NAME]);
    std::iter::successors(name(last), move |n| name(n[0]))
}

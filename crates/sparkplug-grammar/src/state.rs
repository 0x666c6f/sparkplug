//! How far one text has come through a grammar, and the way back.
use crate::automaton::{At, Cursor};
use crate::grammar::Grammar;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Words of heap a new state has room for: enough for most texts without another allocation.
const HEAP: usize = 4096;
/// Heap words beyond what is live at which a commit makes room.
const SLACK: usize = 1024;

/// A number that nothing else has, so that a checkpoint is known to be of another state.
pub(crate) fn number() -> u64 {
    static NUMBERS: AtomicU64 = AtomicU64::new(0);
    NUMBERS.fetch_add(1, Ordering::Relaxed)
}

/// A position in a grammar: the bytes so far, as far as they matter to what may follow.
///
/// [`checkpoint`](GrammarState::checkpoint) and [`rollback`](GrammarState::rollback) take constant
/// time and do not allocate, whatever lies between them.
#[derive(Debug)]
pub struct GrammarState {
    pub(crate) grammar: Arc<Grammar>,
    pub(crate) heap: Vec<u32>,
    pub(crate) cursor: Cursor,
    pub(crate) id: u64,
    /// The checkpoints that can still be rolled back to, by serial number, the oldest first.
    marks: Vec<u64>,
    serial: u64,
    /// Nothing has been taken since the last of them was made or returned to.
    at_mark: bool,
    /// Length of the heap after the last commit.
    live: usize,
    /// For the walks of the vocabulary: a cursor and the length of its heap, per byte of a token.
    pub(crate) path: Vec<(Cursor, u32)>,
}

/// A position of one state to return to. It is good until the state returns to an earlier one or
/// commits.
#[derive(Debug, Clone, Copy)]
pub struct Checkpoint {
    state: u64,
    cursor: Cursor,
    heap: usize,
    serial: u64,
}

impl GrammarState {
    /// Before the first byte.
    pub fn new(grammar: &Arc<Grammar>) -> GrammarState {
        let mut heap = Vec::with_capacity(HEAP);
        let cursor = grammar.start(&mut heap);
        GrammarState {
            grammar: grammar.clone(),
            live: heap.len(),
            heap,
            cursor,
            id: number(),
            marks: Vec::with_capacity(64),
            serial: 0,
            at_mark: false,
            path: Vec::with_capacity(256),
        }
    }

    pub fn grammar(&self) -> &Arc<Grammar> {
        &self.grammar
    }

    /// Takes all of `bytes`, or none and returns false if they cannot follow. They may begin and
    /// end anywhere: in the middle of a name, of an escape or of a character.
    #[must_use]
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        let (cursor, len) = (self.cursor, self.heap.len());
        let taken = bytes.iter().all(|b| self.grammar.step(&mut self.heap, &mut self.cursor, *b));
        if !taken {
            self.cursor = cursor;
            self.heap.truncate(len);
        }
        self.at_mark &= !taken;
        taken
    }

    /// Whether what has been taken is a complete text.
    pub fn can_end(&mut self) -> bool {
        self.grammar.can_end(&mut self.heap, &self.cursor)
    }

    /// Ends the text, if it is complete: nothing may follow.
    #[must_use]
    pub fn end(&mut self) -> bool {
        let can = self.can_end();
        if can {
            self.cursor.at = At::Ended;
            self.at_mark = false;
        }
        can
    }

    pub fn is_ended(&self) -> bool {
        self.cursor.at == At::Ended
    }

    /// Writes the bytes that must follow, up to the first place where there is a choice or where the
    /// text may end, and returns how many. The state does not move.
    ///
    /// How much is certain depends on the [options](crate::GrammarOptions): where whitespace, the
    /// order of members or escapes are free, hardly anything is.
    pub fn forced(&mut self, out: &mut [u8]) -> usize {
        self.read_forced(|bytes| out.iter_mut().zip(bytes).map(|(out, b)| *out = b).count())
    }

    /// Has `read` go through the bytes that [must follow](Self::forced). Each is looked for when it is read,
    /// and for each every alternative of the grammar is asked: whoever needs a few should read no more.
    pub(crate) fn read_forced<T>(&mut self, read: impl FnOnce(&mut dyn Iterator<Item = u8>) -> T) -> T {
        let (mut cursor, len) = (self.cursor, self.heap.len());
        let bytes = std::iter::from_fn(|| {
            let b = self.grammar.only_byte(&mut self.heap, &mut cursor)?;
            self.grammar.step(&mut self.heap, &mut cursor, b);
            Some(b)
        });
        let result = read(&mut bytes.fuse());
        self.heap.truncate(len);
        result
    }

    /// Remembers this position.
    pub fn checkpoint(&mut self) -> Checkpoint {
        let serial = match self.marks.last() {
            // Where nothing has been taken since, the last one will do.
            Some(last) if self.at_mark => *last,
            _ => {
                self.serial += 1;
                self.marks.push(self.serial);
                self.at_mark = true;
                self.serial
            }
        };
        Checkpoint { state: self.id, cursor: self.cursor, heap: self.heap.len(), serial }
    }

    /// Returns to a checkpoint, which stays good; those made after it do not.
    ///
    /// # Panics
    /// If the state has returned to an earlier checkpoint or committed since this one was made, or
    /// if it is of another state.
    pub fn rollback(&mut self, to: &Checkpoint) {
        assert_eq!(to.state, self.id, "a checkpoint of another state");
        let known = self.marks.binary_search(&to.serial).expect("a checkpoint that is still good");
        self.marks.truncate(known + 1);
        self.at_mark = true;
        self.cursor = to.cursor;
        self.heap.truncate(to.heap);
    }

    /// Forgets the checkpoints and frees what only they needed.
    pub fn commit(&mut self) {
        self.marks.clear();
        self.at_mark = false;
        if self.heap.len() > 2 * self.live + SLACK {
            self.grammar.compact(&mut self.heap, &mut self.cursor);
            self.live = self.heap.len();
        }
    }

    /// An independent state at the same position, without checkpoints.
    pub fn fork(&self) -> GrammarState {
        let mut fork = GrammarState::new(&self.grammar);
        self.fork_into(&mut fork);
        fork
    }

    /// Makes `other` a fork of this state. It keeps its memory, so this rarely allocates.
    pub fn fork_into(&self, other: &mut GrammarState) {
        if !Arc::ptr_eq(&self.grammar, &other.grammar) {
            other.grammar = self.grammar.clone();
        }
        other.heap.clone_from(&self.heap);
        other.cursor = self.cursor;
        other.marks.clear();
        other.at_mark = false;
        other.live = self.live;
        // Serial numbers go on, so a checkpoint of the past is not taken for a new one.
    }
}

impl Clone for GrammarState {
    fn clone(&self) -> GrammarState {
        self.fork()
    }
}

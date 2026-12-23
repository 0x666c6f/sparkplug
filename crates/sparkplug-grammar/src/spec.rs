//! A grammar next to a model that speculates: masks for all rows of a window at once.
//!
//! A step of the engine runs a *window*: row 0 is the last token that was emitted, and every other
//! row is a draft that follows the token of an earlier row, its parent. In a chain that is the row
//! before it; several drafts for the same place make a tree. The token sampled at a row is what the
//! model says after the path that leads there, and a draft is kept if it is the token sampled at
//! its parent.
//!
//! With a grammar the only difference is a mask per row, for the state after the path to that row.
//! This is the state that a decoder without speculation would be in after the same tokens, and a
//! mask is a function of that state alone. So the masked token of a row is the one that such a
//! decoder would sample there, and speculation changes the speed and no token.
use crate::automaton::{At, Cursor};
use crate::grammar::Grammar;
use crate::state::GrammarState;
use crate::vocab::{mask_has, put, Allowed, VocabMaskIndex};
use std::sync::Arc;

/// Rows of a window at most: the bits of what [`SpecGrammarSession::mask_tree`] returns.
pub const MAX_ROWS: usize = 64;

/// The way of one text through a grammar, token by token.
#[derive(Debug, Clone)]
pub struct SpecGrammarSession {
    index: Arc<VocabMaskIndex>,
    state: GrammarState,
    terminators: Vec<u32>,
    /// Of the window that is looked at: the state after each row.
    rows: Vec<Cursor>,
    commits: u64,
}

impl SpecGrammarSession {
    /// Before the first token of a text. `terminators` are the tokens that may come when the text
    /// is complete, such as the end of the turn; they are never part of it.
    pub fn new(grammar: &Arc<Grammar>, index: &Arc<VocabMaskIndex>, terminators: &[u32]) -> SpecGrammarSession {
        assert!(terminators.iter().all(|t| (*t as usize) < index.tokens()), "terminators are tokens of the vocabulary");
        let (state, rows) = (GrammarState::new(grammar), Vec::with_capacity(MAX_ROWS));
        SpecGrammarSession { index: index.clone(), state, terminators: terminators.to_vec(), rows, commits: 0 }
    }

    /// An independent session at the same place, as for a second answer to the same prompt.
    pub fn fork(&self) -> SpecGrammarSession {
        self.clone()
    }

    pub fn index(&self) -> &Arc<VocabMaskIndex> {
        &self.index
    }

    /// The state after the committed tokens.
    pub fn state(&self) -> &GrammarState {
        &self.state
    }

    pub(crate) fn terminators(&self) -> &[u32] {
        &self.terminators
    }

    /// Whether a terminator has been committed: nothing follows.
    pub fn is_ended(&self) -> bool {
        self.state.is_ended()
    }

    /// Tells this place of this session from every other: what is known of one is good as long as
    /// the number is the same.
    pub(crate) fn place(&self) -> (u64, u64) {
        (self.state.id, self.commits)
    }

    /// The mask for the next token: a window without drafts.
    pub fn mask(&mut self, mask: &mut [u64]) -> Allowed {
        self.mask_of(self.state.cursor, mask)
    }

    /// The mask for the token after some drafts, which is that of one row of a window. There is no
    /// such token if the drafts do not follow the grammar or if one of them ends the text; then the
    /// mask is left as it was.
    pub fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed> {
        let len = self.state.heap.len();
        let at = drafts.iter().try_fold(self.state.cursor, |at, token| self.after(at, *token));
        let allowed = at.filter(|at| at.at != At::Ended).map(|at| self.mask_of(at, mask));
        self.state.heap.truncate(len);
        allowed
    }

    fn mask_of(&mut self, at: Cursor, mask: &mut [u64]) -> Allowed {
        let mut allowed = self.index.mask_at(&mut self.state, at, mask);
        for t in &self.terminators {
            let was = mask_has(mask, *t);
            put(mask, *t, allowed.end);
            allowed.tokens = allowed.tokens + allowed.end as usize - was as usize;
        }
        allowed
    }

    /// The state after a token, or none if it cannot follow.
    fn after(&mut self, at: Cursor, token: u32) -> Option<Cursor> {
        let GrammarState { grammar, heap, .. } = &mut self.state;
        if self.terminators.contains(&token) {
            return grammar.can_end(heap, &at).then_some(Cursor { at: At::Ended, ..at });
        }
        let (len, mut cursor) = (heap.len(), at);
        let bytes = self.index.bytes(token);
        let follows = !bytes.is_empty() && bytes.iter().all(|b| grammar.step(heap, &mut cursor, *b));
        if !follows {
            heap.truncate(len);
        }
        follows.then_some(cursor)
    }

    /// Takes tokens for good: those of a step that were accepted, and the one sampled after them.
    /// If one of them cannot follow it takes none and returns false.
    #[must_use]
    pub fn commit(&mut self, tokens: &[u32]) -> bool {
        let (len, mut at) = (self.state.heap.len(), self.state.cursor);
        for token in tokens {
            let Some(next) = self.after(at, *token) else {
                self.state.heap.truncate(len);
                return false;
            };
            at = next;
        }
        self.state.cursor = at;
        self.state.commit();
        self.commits += 1;
        true
    }

    /// Lets nothing come any more, as behind the end of the text.
    #[cfg(feature = "engine")]
    pub(crate) fn close(&mut self) {
        self.state.cursor.at = At::Ended;
        self.commits += 1;
    }

    /// Takes the beginning of the text, which is there already and need not be made of tokens. Returns
    /// false and takes nothing if no text begins like that.
    #[must_use]
    pub(crate) fn resume(&mut self, beginning: &[u8]) -> bool {
        let taken = self.state.advance(beginning);
        self.state.commit();
        self.commits += 1;
        taken
    }

    /// Whether the text is complete after some drafts, and nothing can be added to it.
    pub(crate) fn is_full(&mut self, drafts: &[u32]) -> bool {
        let len = self.state.heap.len();
        let at = drafts.iter().try_fold(self.state.cursor, |at, token| self.after(at, *token));
        let GrammarState { grammar, heap, .. } = &mut self.state;
        // Within a text it is not complete. To find a byte that follows there may take hundreds of looks.
        let is_full = at.filter(|at| grammar.can_end(heap, at)).is_some_and(|at| {
            let stops = |b: u8| {
                let len = heap.len();
                let follows = grammar.step(heap, &mut at.clone(), b);
                heap.truncate(len);
                !follows
            };
            grammar.candidates(&at.at, stops)
        });
        self.state.heap.truncate(len);
        is_full
    }

    /// The states after the rows of a window, which share the heap: none of them goes back.
    /// Bit r of the result is set if the tokens up to row r follow the grammar.
    fn window(&mut self, rows: usize, token: impl Fn(usize) -> u32, parent: impl Fn(usize) -> usize) -> u64 {
        assert!((1..=MAX_ROWS).contains(&rows), "a window of {rows} rows");
        self.rows.clear();
        self.rows.push(self.state.cursor);
        let mut live = 1;
        for row in 1..rows {
            let parent = parent(row);
            assert!(parent < row, "row {row} comes before its parent {parent}");
            let next = if live >> parent & 1 != 0 { self.after(self.rows[parent], token(row)) } else { None };
            live |= (next.is_some() as u64) << row;
            self.rows.push(next.unwrap_or(self.state.cursor));
        }
        live
    }

    fn window_masks(&mut self, live: u64, masks: &mut [u64]) {
        let words = self.index.words();
        assert_eq!(masks.len(), self.rows.len() * words, "a mask per row");
        for row in 0..self.rows.len() {
            let mask = &mut masks[row * words..][..words];
            if live >> row & 1 != 0 {
                self.mask_of(self.rows[row], mask);
            } else {
                mask.fill(0);
            }
        }
    }

    /// How many of the drafts, one after the other, follow the grammar. The others need not be run.
    pub fn check_chain(&mut self, drafts: &[u32]) -> usize {
        let len = self.state.heap.len();
        let live = self.window(drafts.len() + 1, |row| drafts[row - 1], |row| row - 1);
        self.state.heap.truncate(len);
        live.trailing_ones() as usize - 1
    }

    /// The masks of a window whose drafts follow one another, and how many of them follow the
    /// grammar.
    ///
    /// `masks` has [`words`](VocabMaskIndex::words) words for each row, and one row more than there
    /// are drafts: the first for the token after what is committed, the next for the one after the
    /// first draft. The rows from the first draft on that does not follow the grammar are empty, and
    /// so is the one after a terminator; the token sampled before them is another one, or the last.
    pub fn mask_chain(&mut self, drafts: &[u32], masks: &mut [u64]) -> usize {
        let len = self.state.heap.len();
        let live = self.window(drafts.len() + 1, |row| drafts[row - 1], |row| row - 1);
        self.window_masks(live, masks);
        self.state.heap.truncate(len);
        live.trailing_ones() as usize - 1
    }

    /// Which rows of a tree of drafts follow the grammar: bit r is for row r.
    ///
    /// Row 0 stands for the committed tokens, so `tokens[0]` and `parents[0]` say nothing. The
    /// parent of any other row is a row before it.
    pub fn check_tree<P: Copy + Into<u32>>(&mut self, tokens: &[u32], parents: &[P]) -> u64 {
        assert_eq!(tokens.len(), parents.len(), "a parent per token");
        let len = self.state.heap.len();
        let live = self.window(tokens.len(), |row| tokens[row], |row| parents[row].into() as usize);
        self.state.heap.truncate(len);
        live
    }

    /// The masks of a window that is a tree, a row after the other, and which rows follow the
    /// grammar. See [`check_tree`](Self::check_tree) for the tree and
    /// [`mask_chain`](Self::mask_chain) for the masks.
    pub fn mask_tree<P: Copy + Into<u32>>(&mut self, tokens: &[u32], parents: &[P], masks: &mut [u64]) -> u64 {
        assert_eq!(tokens.len(), parents.len(), "a parent per token");
        let len = self.state.heap.len();
        let live = self.window(tokens.len(), |row| tokens[row], |row| parents[row].into() as usize);
        self.window_masks(live, masks);
        self.state.heap.truncate(len);
        live
    }

    /// Drafts for what must follow the committed tokens and then `drafts[..len]`, written after
    /// those. Returns how many drafts there are then: `len`, if nothing is certain there or if the
    /// drafts do not follow the grammar.
    ///
    /// They are drafts like any other, to be verified: the text is certain, and how the model cuts
    /// it into tokens is not.
    pub fn fast_forward(&mut self, drafts: &mut [u32], len: usize) -> usize {
        if len == drafts.len() {
            return len;
        }
        let (from, heap) = (self.state.cursor, self.state.heap.len());
        let mut at = Some(from);
        for token in &drafts[..len] {
            at = at.and_then(|at| self.after(at, *token));
        }
        let mut more = 0;
        if let Some(at) = at {
            self.state.cursor = at;
            more = self.index.fast_forward(&mut self.state, &mut drafts[len..]);
            self.state.cursor = from;
        }
        self.state.heap.truncate(heap);
        len + more
    }
}

//! What a prompt has in common with others: with what the slots hold, and with the prompts that are
//! read at the same time.
//!
//! Requests that arrive together often begin alike — the same instructions, the same document — and
//! the prefix cache has nothing for any of them yet. One of them reads that part and the others
//! wait for it: a request takes its slot, and with it the longest cached prefix, only once the one
//! ahead of it has read what their prompts share and left a checkpoint at the end of it
//! ([`meeting_point`]). Waiting costs a request nothing it would not have spent on those rows
//! itself, because its turns go to its reader (`prefill::Turns`), and it always waits for a request
//! that came before it, so nobody waits for ever.
use crate::ids::{Position, SlotId, TokenId};
use crate::state::StatePool;

use super::prefill::PASS_ROWS;

/// The rows a request must save to wait for another: what a pass costs whatever its length.
pub(super) const WORTH_WAITING: Position = PASS_ROWS;

pub(super) fn common_prefix(a: &[TokenId], b: &[TokenId]) -> usize {
    // Blocks compare as memory does, which is many times faster than token by token.
    const BLOCK: usize = 256;
    let same = a.chunks_exact(BLOCK).zip(b.chunks_exact(BLOCK)).take_while(|(x, y)| x == y).count() * BLOCK;
    same + a[same..].iter().zip(&b[same..]).take_while(|(x, y)| x == y).count()
}

/// Where a request for `prompt` can start once `reader` is read as far as that: the last grid
/// position before their prompts part, or the end of `reader` if `prompt` holds all of it, where the
/// engine keeps a checkpoint of every prompt it has read.
///
/// Before, not at: the drafter's KV row of a position is made with the token after it, so a state at
/// the very position where two prompts part comes with a row that is right for one of them only.
pub(super) fn meeting_point(reader: &[TokenId], prompt: &[TokenId]) -> Position {
    let common = common_prefix(reader, prompt) as Position;
    if common == reader.len() as Position {
        common - 1
    } else {
        common.saturating_sub(1) / 64 * 64
    }
}

/// What one slot holds of a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    /// The tokens its history shares with the prompt.
    shared: Position,
    /// The prompt goes on with another token than the slot's conversation does, or the slot does not
    /// know how its conversation goes on. The drafter's KV row of position `shared − 1` was made
    /// with that token, and is of no use to the prompt.
    parts: bool,
    /// A request has the slot.
    taken: bool,
    checkpoints: Vec<Position>,
}

/// What the slots hold of a prompt: the search [`StatePool::acquire_for`] makes, ahead of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Offer {
    slots: Vec<Held>,
    /// The prompt's last position: its token is the first step's, whatever is cached.
    last: Position,
    /// Whether a prefix resumes only at a checkpoint, as with recurrent state, or anywhere.
    grid: bool,
}

impl Offer {
    /// `next[slot]` is the token after the last one of the slot's history, where the engine knows it:
    /// the one the drafter's last KV row there was made with. To a request that `drafts`, a slot offers what
    /// it has the drafter's KV rows of. `taken[slot]` says whether a request has the slot.
    pub fn of(pool: &dyn StatePool, next: &[Option<TokenId>], taken: &[bool], prompt: &[TokenId], drafts: bool) -> Offer {
        let held = |((slot, next), &taken): ((usize, &Option<TokenId>), &bool)| {
            let history = pool.history(slot as SlotId);
            let usable = if drafts { pool.drafted(slot as SlotId) as usize } else { history.len() };
            let shared = common_prefix(&history[..usable], prompt);
            let parts = history.get(shared).or(next.as_ref()) != prompt.get(shared);
            let checkpoints = if shared == 0 { vec![] } else { pool.checkpoints(slot as SlotId).iter().map(|c| c.0).collect() };
            Held { shared: shared as Position, parts, taken, checkpoints }
        };
        Offer { slots: next.iter().enumerate().zip(taken).map(held).collect(), last: prompt.len() as Position - 1, grid: pool.geometry().recurrent_bytes > 0 }
    }

    /// Where a request resumes that shows the pool the first `shown` tokens of its prompt; and
    /// whether the drafter's KV row before that position may be another conversation's.
    fn resume(&self, shown: Position) -> (Position, bool) {
        let mut best = ((0, false, 0), false);
        for s in &self.slots {
            let limit = s.shared.min(self.last).min(shown);
            let at = if self.grid { s.checkpoints.iter().copied().filter(|&p| p <= limit).max().unwrap_or(0) } else { limit };
            let foreign = at > 0 && at == s.shared && s.parts;
            // The pool's order: of two slots that offer as much one that nobody has, and then the one that shares more.
            // Of two that are alike in that too, either may be its choice, and of two at work as well: it passes over one
            // whose rows are in doubt.
            let rank = (at, !s.taken, if s.taken { 0 } else { s.shared.min(shown) });
            best = match rank.cmp(&best.0) {
                std::cmp::Ordering::Greater => (rank, foreign),
                std::cmp::Ordering::Equal => (rank, best.1 | foreign),
                std::cmp::Ordering::Less => best,
            };
        }
        (best.0 .0, best.1)
    }

    /// The most tokens of the prompt that any slot has.
    pub fn longest(&self) -> Position {
        self.slots.iter().map(|s| s.shared).max().unwrap_or(0)
    }

    /// Where the request resumes, and how many tokens of its prompt to show the pool for that. A
    /// request that `drafts` does not start where a cached conversation parts from its prompt, but
    /// at a checkpoint before: it would keep the drafter's KV row of the position before, made with
    /// the other conversation's next token. (The row cannot be made again from the state after it.)
    pub fn best(&self, drafts: bool) -> (Position, usize) {
        let mut shown = self.last + 1;
        loop {
            match self.resume(shown) {
                (at, true) if drafts => shown = at - 1,
                (at, _) => return (at, shown as usize),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_are_compared_across_blocks() {
        let a: Vec<TokenId> = (0..1_000).collect();
        for n in [0usize, 1, 255, 256, 257, 511, 512, 999] {
            let mut b = a.clone();
            b[n] = 5_000;
            assert_eq!((common_prefix(&a, &b), common_prefix(&b, &a)), (n, n));
            assert_eq!((common_prefix(&a, &a[..n]), common_prefix(&a[..n], &a)), (n, n));
        }
        assert_eq!(common_prefix(&a, &a), 1_000);
    }

    #[test]
    fn prompts_meet_at_the_last_grid_position_before_they_part() {
        let reader: Vec<TokenId> = (0..500).collect();
        let parts_at = |n: usize| meeting_point(&reader, &[&reader[..n], &[9_999; 40]].concat());
        assert_eq!([0, 1, 64, 65, 128, 129, 499].map(parts_at), [0, 0, 0, 64, 64, 128, 448]);
        // A prompt that holds all of the other's meets it at its end, off the grid; one that ends
        // inside it, on the grid.
        assert_eq!((meeting_point(&reader, &reader), parts_at(500)), (499, 499));
        assert_eq!([300, 321, 64, 65, 1].map(|n| meeting_point(&reader, &reader[..n])), [256, 320, 0, 64, 0]);
    }

    fn held(shared: Position, parts: bool, checkpoints: &[Position]) -> Held {
        Held { shared, parts, taken: false, checkpoints: checkpoints.to_vec() }
    }

    #[test]
    fn a_request_that_drafts_resumes_before_the_token_where_a_conversation_parts_from_it() {
        let offer = |slots: &[Held]| Offer { slots: slots.to_vec(), last: 999, grid: true };
        // Inside the shared prefix nothing is another conversation's.
        let o = offer(&[held(200, true, &[64, 128, 192, 256])]);
        assert_eq!((o.best(true), o.best(false)), ((192, 1_000), (192, 1_000)));
        // The checkpoint is where they part: the one before, and the pool is shown a token less.
        let o = offer(&[held(192, true, &[64, 128, 192, 256])]);
        assert_eq!((o.best(true), o.best(false)), ((128, 191), (192, 1_000)));
        assert_eq!(offer(&[held(192, true, &[192])]).best(true), (0, 191));
        // The conversation goes on as the prompt does, as far as the slot knows.
        assert_eq!(offer(&[held(192, false, &[64, 192])]).best(true), (192, 1_000));
        // Another slot offers as much and shares more: that one is the pool's choice, unless a request has it.
        let (longer, parted) = (held(300, false, &[192]), held(192, true, &[128, 192]));
        for slots in [[longer.clone(), parted.clone()], [parted.clone(), longer.clone()]] {
            assert_eq!(offer(&slots).best(true), (192, 1_000));
        }
        assert_eq!(offer(&[Held { taken: true, ..longer.clone() }, parted.clone()]).best(true), (128, 191));
        assert_eq!(offer(&[Held { taken: true, ..longer }, Held { taken: true, ..parted }]).best(true), (128, 191));
        // Two that share as much, and the next best is no better.
        let o = offer(&[held(192, false, &[192]), held(192, true, &[128, 192])]);
        assert_eq!(o.best(true), (128, 191), "the pool may choose either");
        let o = offer(&[held(192, true, &[192]), held(128, true, &[64, 128]), held(70, true, &[64])]);
        assert_eq!(o.best(true), (64, 127));
        // Without recurrent state a prefix resumes anywhere, but for the prompt's last token.
        let o = Offer { slots: vec![held(100, true, &[]), held(90, true, &[])], last: 999, grid: false };
        assert_eq!((o.best(true), o.best(false)), ((99, 99), (100, 1_000)));
        assert_eq!(Offer { slots: vec![held(1_000, true, &[])], last: 999, grid: false }.best(true), (999, 1_000));
        assert_eq!(offer(&[]).best(true), (0, 1_000));
    }
}

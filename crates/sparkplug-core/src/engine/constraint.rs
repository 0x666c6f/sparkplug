//! What the engine asks of a [`Constraint`] beside the masks and the drafts of a window.
use crate::constraint::Constraint;
use crate::ids::{Position, TokenId};

/// How many of `tokens`, one after the other, may follow what was emitted.
pub(super) fn allowed(c: &mut dyn Constraint, tokens: &[TokenId]) -> usize {
    c.allowed(tokens)
}

/// The position whose variate draws the token at `position` again: one no text reaches.
pub(super) fn redrawn(position: Position) -> Position {
    position | 1 << 63
}

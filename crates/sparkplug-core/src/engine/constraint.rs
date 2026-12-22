//! What the engine asks of a [`Constraint`] beside the masks and the drafts of a window.
use smallvec::SmallVec;

use crate::constraint::Constraint;
use crate::ids::{Position, TokenId};

/// How many of `tokens`, one after the other, may follow what was emitted.
pub(super) fn allowed(c: &mut dyn Constraint, tokens: &[TokenId]) -> usize {
    let mut drafts: SmallVec<[TokenId; 8]> = tokens.into();
    let n = c.draft(&mut drafts, tokens.len()).min(tokens.len());
    // In the place of a token that is not allowed there may be one that is certain.
    tokens.iter().zip(&drafts[..n]).take_while(|(token, draft)| token == draft).count()
}

/// The position whose variate draws the token at `position` again: one no text reaches.
pub(super) fn redrawn(position: Position) -> Position {
    position | 1 << 63
}

//! What a request may say: the hook for structured output (ADR-015; docs/V2_GRAMMAR_CONSTRAINED.md §7).
//!
//! The engine knows no grammar. A request brings a [`Constraint`], which follows the tokens it emits and
//! says which may come next; the engine sees to it that no other comes.
//!
//! **Which token comes.** The one sampled for the position, as without a constraint, if it is allowed. If
//! not, one is drawn again among the allowed ones, with the request's sampling parameters (`min_p` and
//! `top_p` relative to the best *allowed* token) and a second variate of its seed and position. Both are
//! functions of the tokens before, of the logits and of the seed, so a request emits the same tokens at
//! every K, beside any neighbour, and whether the device or the host samples it. Log-probabilities stay
//! the model's.
//!
//! **What it costs.** Most tokens a model says under a constraint are allowed, and the step's own head and
//! sampler serve them, the Q2 screen included. A step with a token refused goes on from the full head's
//! logits, as one does whose screen overflowed. What may come at the rows of a window follows from its
//! drafts and not from its logits, so the masks are made while the device computes these logits, and the
//! step does not wait for them: in each step that has the full head anyway, and behind the screen in those
//! that need it after all.
//!
//! **Text that is certain** — the name of a key, a brace — is drafted: [`Constraint::draft`] cuts the
//! drafts of a window where they would break the rules and goes on with what must follow. These are
//! drafts like any other. How a model cuts a text into tokens is its own affair, so a forced draft can be
//! refused; then the window ends before it, and nothing of it is left in the slot or in the constraint,
//! which takes only what was emitted.
//!
//! **Where nothing may follow** and the text is not at its end, the request fails, by itself: the error
//! is its last event, behind the tokens up to there, and the engine and the other requests go on.
use smallvec::SmallVec;

use crate::ids::TokenId;

/// Follows the text of one request and says what may come next.
pub trait Constraint: Send + Sync + std::fmt::Debug {
    /// Remaining prompt tokens, each the only ID allowed at its position. A forced sequence of
    /// bytes can have several tokenizations, so a grammar should leave this empty.
    fn dictated_tokens(&self) -> &[TokenId] {
        &[]
    }
    /// Which tokens may come after the tokens emitted, and after each of `drafts` behind them: a mask of
    /// `vocab_size.div_ceil(64)` words for each of these `drafts.len() + 1` places, in which bit `t % 64`
    /// of word `t / 64` stands for token `t`. All bits are 0 at first, and `drafts` are what
    /// [`draft`](Self::draft) has left in the window. Asked before anybody knows which tokens come, so
    /// often for nothing: the text stands where it stood.
    ///
    /// A token that ends the text is one of the request's stop tokens (the architecture's EOS among
    /// them), and allowed where the text is complete. A mask without a token, at a place the text comes
    /// to, ends the request with an error.
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]);
    /// Cuts `drafts[..len]` where they break the rules, writes drafts behind them for the text that is
    /// certain there, as far as `drafts` goes, and returns how many there are then. Nothing follows a
    /// token that ends the text. It has to agree with [`masks`](Self::masks).
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize;
    /// How many of `tokens`, one after the other, may come after the tokens emitted: those that
    /// [`draft`](Self::draft) keeps. The engine asks this of what was sampled and of drafts, several times
    /// in a step, and reads nothing else. So a constraint that has to search for text that is certain should
    /// answer by itself: by default `draft` does, and what it finds behind the tokens is thrown away.
    fn allowed(&mut self, tokens: &[TokenId]) -> usize {
        let mut drafts: SmallVec<[TokenId; 8]> = tokens.into();
        let n = self.draft(&mut drafts, tokens.len()).min(tokens.len());
        // In the place of a token that is not allowed there may be one that is certain.
        tokens.iter().zip(&drafts[..n]).take_while(|(token, draft)| token == draft).count()
    }
    /// Takes the tokens a step emitted. Each was allowed where it stands.
    fn commit(&mut self, emitted: &[TokenId]);
    /// Whether the text comes to an end behind which nothing may follow. Then the request cannot ignore its stop
    /// tokens (`ignore_eos`).
    fn has_an_end(&self) -> bool {
        true
    }
    /// Another one at the same place, which goes on by itself: a request can be cloned.
    fn boxed(&self) -> Box<dyn Constraint>;
}

impl Clone for Box<dyn Constraint> {
    fn clone(&self) -> Self {
        (**self).boxed()
    }
}

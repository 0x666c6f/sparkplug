//! How likely the model finds a text that is known: `/v1/completions` with `echo` and `logprobs`.
//!
//! Prefill has no answer to that, for its head runs over the last row alone. So the text goes through decode
//! windows: the prompt of the request is its first token, and a [`Dictation`] allows none but the others,
//! one after the other. All of it is certain, so every window is full and none of it is refused, and with
//! [`GenerateRequest::logprobs`](super::GenerateRequest::logprobs) each token comes with the log-probability
//! that the model has for it behind those before. No kernel is new, and what is computed is what a request
//! that says the same tokens by itself computes.
//!
//! Behind its end the request goes on by itself, as if the whole text had been its prompt. A stop token
//! within the text ends the request there.
use std::sync::Arc;

use crate::constraint::Constraint;
use crate::ids::TokenId;

/// Allows the tokens of one text, and any behind it.
#[derive(Debug, Clone)]
pub struct Dictation {
    text: Arc<[TokenId]>,
    said: usize,
}

impl Dictation {
    /// `text`: tokens of the vocabulary. The engine tests those of a request's prompt, and not these.
    pub fn of(text: &[TokenId]) -> Dictation {
        Dictation { text: text.into(), said: 0 }
    }

    /// What is still to be said.
    fn left(&self) -> &[TokenId] {
        self.text.get(self.said..).unwrap_or(&[])
    }
}

impl Constraint for Dictation {
    fn dictated_tokens(&self) -> &[TokenId] {
        self.left()
    }

    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        let words = masks.len() / (drafts.len() + 1);
        for (place, mask) in masks.chunks_exact_mut(words).enumerate() {
            match self.left().get(place) {
                Some(&token) => mask[token as usize / 64] = 1 << (token % 64),
                None => mask.fill(u64::MAX),
            }
        }
    }

    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let left = self.left();
        let right = drafts[..len].iter().zip(left).take_while(|(draft, token)| draft == token).count();
        // Drafts that agree as far as the text goes may go on behind it.
        let kept = if right == left.len() { len } else { right };
        let certain = left.len().min(drafts.len());
        if certain > kept {
            drafts[kept..certain].copy_from_slice(&left[kept..certain]);
        }
        kept.max(certain)
    }

    fn commit(&mut self, emitted: &[TokenId]) {
        self.said += emitted.len();
    }

    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_allows_its_text_and_then_anything() {
        let mut d = Dictation::of(&[5, 70, 7]);
        let mut drafts = [0; 5];
        assert_eq!((d.draft(&mut drafts, 0), &drafts[..3]), (3, &[5, 70, 7][..]), "what is certain");
        // Drafts that go another way are put right, and those behind the text stay.
        let mut drafts = [5, 71, 7, 8, 9];
        assert_eq!((d.draft(&mut drafts, 5), &drafts[..3]), (3, &[5, 70, 7][..]));
        let mut drafts = [5, 70, 7, 8, 9];
        assert_eq!((d.draft(&mut drafts, 5), drafts), (5, [5, 70, 7, 8, 9]));
        // As far as there is room, and no draft that was not there.
        let mut drafts = [5, 0];
        assert_eq!((d.draft(&mut drafts, 1), drafts), (2, [5, 70]));

        let mut masks = [0; 8];
        d.masks(&[5, 70, 7], &mut masks);
        assert_eq!(masks, [1 << 5, 0, 0, 1 << 6, 1 << 7, 0, u64::MAX, u64::MAX]);
        d.commit(&[5, 70]);
        let mut again = d.boxed();
        d.commit(&[7, 8]);
        let mut drafts = [9, 9];
        assert_eq!((d.draft(&mut drafts, 2), drafts), (2, [9, 9]), "it was said to the end, and one more");
        assert_eq!((again.draft(&mut drafts, 2), drafts[0]), (1, 7));
    }
}

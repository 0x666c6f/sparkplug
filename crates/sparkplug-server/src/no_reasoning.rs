//! `--effort-none hold`: an answer to `reasoning_effort: "none"` has no reasoning (API_AND_CLI.md §6.4).
//!
//! The model has efforts from `low` to `max` and no word for none. A prompt that only leaves the effort out does not keep
//! it from thinking: it begins every answer with `[THINK]`, and is so sure of it that what else it could begin with is
//! noise. So two things are done. The prompt ends in an empty section, `[THINK][/THINK]`, behind which the model answers
//! as it does after thinking ([`MistralV15::empty_reasoning`](crate::template::MistralV15)). And here the two marks are no
//! tokens of the answer, so that it cannot open another section.
use sparkplug_core::constraint::Constraint;
use sparkplug_core::ids::TokenId;

use crate::prompt::{Conversation, Start};
use crate::schema::ReasoningEffort;
use crate::{AppState, EffortNone};

/// Any token but the marks of reasoning, and of the others those that `rules` allow, if there are any.
#[derive(Debug, Clone)]
struct NoReasoning {
    /// `[THINK]` and `[/THINK]`.
    marks: [TokenId; 2],
    rules: Option<Box<dyn Constraint>>,
}

/// Holds the answer to a conversation that asks for no reasoning to that, beside the `rules` it has anyway. Without
/// the setting, and for every other conversation, these are returned as they are.
pub(crate) fn hold(s: &AppState, conversation: &Conversation, start: &Start, rules: Option<Box<dyn Constraint>>) -> Option<Box<dyn Constraint>> {
    let asked = match conversation {
        // The renderer has filled in the effort that counts.
        Conversation::Mistral { request, .. } => request.reasoning_effort.as_deref() == Some(ReasoningEffort::None.as_str()),
        // Such a format says in the prompt that there is none, or has no way to say it.
        Conversation::Native(_) => false,
    };
    // A client that has begun the reasoning itself wants the rest of it.
    let holds = asked && s.config().effort_none == EffortNone::Hold && *start != Start::Reasoning;
    match s.specials().think.filter(|_| holds) {
        Some((open, close)) => Some(Box::new(NoReasoning { marks: [open, close], rules })),
        None => rules,
    }
}

impl NoReasoning {
    /// How many of `tokens` come before the first mark.
    fn before_a_mark(&self, tokens: &[TokenId]) -> usize {
        tokens.iter().position(|token| self.marks.contains(token)).unwrap_or(tokens.len())
    }
}

impl Constraint for NoReasoning {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        match &mut self.rules {
            Some(rules) => rules.masks(drafts, masks),
            None => masks.fill(u64::MAX),
        }
        let words = masks.len() / (drafts.len() + 1);
        for mask in masks.chunks_exact_mut(words) {
            for mark in self.marks {
                if let Some(word) = mask.get_mut(mark as usize / 64) {
                    *word &= !(1 << (mark % 64));
                }
            }
        }
    }

    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let n = self.rules.as_mut().map_or(len, |rules| rules.draft(drafts, len));
        self.before_a_mark(&drafts[..n])
    }

    fn allowed(&mut self, tokens: &[TokenId]) -> usize {
        let n = self.before_a_mark(tokens);
        self.rules.as_mut().map_or(n, |rules| rules.allowed(&tokens[..n]))
    }

    fn commit(&mut self, emitted: &[TokenId]) {
        if let Some(rules) = &mut self.rules {
            rules.commit(emitted);
        }
    }

    /// Text without reasoning may go on for ever, also behind an end token.
    fn has_an_end(&self) -> bool {
        self.rules.as_ref().is_some_and(|rules| rules.has_an_end())
    }

    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKS: [TokenId; 2] = [34, 35];

    /// Allows the tokens below a limit that every token taken lowers by one, and is certain of token 1 behind a 7.
    #[derive(Debug, Clone)]
    struct Below(TokenId);

    impl Constraint for Below {
        fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
            let words = masks.len() / (drafts.len() + 1);
            for (place, mask) in masks.chunks_exact_mut(words).enumerate() {
                (0..self.0 - place as TokenId).for_each(|t| mask[t as usize / 64] |= 1 << (t % 64));
            }
        }
        fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
            let n = (0..len).take_while(|&i| drafts[i] < self.0 - i as TokenId).count();
            if n == len && n > 0 && n < drafts.len() && drafts[n - 1] == 7 {
                drafts[n] = 1;
                return n + 1;
            }
            n
        }
        fn commit(&mut self, emitted: &[TokenId]) {
            self.0 -= emitted.len() as TokenId;
        }
        fn boxed(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
    }

    fn bits(mask: &[u64]) -> Vec<TokenId> {
        (0..mask.len() as TokenId * 64).filter(|t| mask[*t as usize / 64] >> (t % 64) & 1 == 1).collect()
    }

    #[test]
    fn everything_but_the_marks_may_come_at_every_place() {
        let mut c = NoReasoning { marks: MARKS, rules: None };
        let mut masks = [0; 6];
        c.masks(&[5, 6], &mut masks);
        for mask in masks.chunks(2) {
            assert_eq!(bits(mask), (0..128).filter(|t| !MARKS.contains(t)).collect::<Vec<_>>());
        }
        assert!(!c.has_an_end(), "it goes with `ignore_eos`");
        for (tokens, n) in [(&[][..], 0), (&[5, 2, 7], 3), (&[34, 5], 0), (&[5, 35], 1), (&[5, 6, 34], 2)] {
            assert_eq!(c.allowed(tokens), n, "{tokens:?}");
            let mut drafts = [0; 5];
            drafts[..tokens.len()].copy_from_slice(tokens);
            assert_eq!(c.draft(&mut drafts, tokens.len()), n, "{tokens:?}");
            assert_eq!(drafts[..n], tokens[..n], "drafts that may come stay");
        }
        // Wherever the text stands.
        c.commit(&[5, 2, 7]);
        assert_eq!((c.allowed(&[34]), c.boxed().allowed(&[8, 34])), (0, 1));
    }

    #[test]
    fn the_rules_of_the_request_stand_beside_it() {
        let mut c = NoReasoning { marks: MARKS, rules: Some(Box::new(Below(40))) };
        let mut masks = [0; 4];
        c.masks(&[5], &mut masks);
        assert_eq!(bits(&masks[..2]), (0..34).chain(36..40).collect::<Vec<_>>());
        assert_eq!(bits(&masks[2..]), (0..34).chain(36..39).collect::<Vec<_>>());
        assert!(c.has_an_end(), "theirs");
        for (tokens, n) in [(&[39, 39][..], 1), (&[39, 34], 1), (&[34], 0), (&[39, 38, 5], 3)] {
            assert_eq!(c.allowed(tokens), n, "{tokens:?}");
        }
        // What they are certain of is drafted.
        let mut drafts = [5, 7, 0, 0];
        assert_eq!((c.draft(&mut drafts, 2), drafts), (3, [5, 7, 1, 0]));
        let mut again = c.boxed();
        c.commit(&[5, 7, 1]);
        assert_eq!((c.allowed(&[37]), c.allowed(&[36]), again.allowed(&[37])), (0, 1, 1), "they follow the text, each its own");
    }

    /// Marks beyond the logits of the model cannot come anyway.
    #[test]
    fn a_mark_outside_the_masks_is_no_bit() {
        let mut c = NoReasoning { marks: [34, 300], rules: None };
        let mut masks = [0; 1];
        c.masks(&[], &mut masks);
        assert_eq!(masks[0], !(1 << 34));
    }
}

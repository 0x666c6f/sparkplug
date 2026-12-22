//! The sessions of this crate as constraints of the engine (feature `engine`): a request brings one as its
//! `GenerateRequest::constraint` (docs/V2_GRAMMAR_CONSTRAINED.md §7.2).
use sparkplug_core::constraint::Constraint;
use sparkplug_core::ids::TokenId;

use crate::{AnswerSession, SpecGrammarSession};

macro_rules! constraint {
    ($session:ident) => {
        impl Constraint for $session {
            fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
                self.mask_chain(drafts, masks);
            }

            fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
                let follow = self.check_chain(&drafts[..len]);
                self.fast_forward(drafts, follow)
            }

            /// # Panics
            /// If one of them cannot come here. The engine emits only what was allowed, so it has gone wrong, and
            /// what it says from here on is not what the request was promised.
            fn commit(&mut self, emitted: &[TokenId]) {
                let taken = $session::commit(self, emitted);
                assert!(taken, "the engine emitted {emitted:?}, which cannot come here");
            }

            fn boxed(&self) -> Box<dyn Constraint> {
                Box::new(self.clone())
            }
        }
    };
}

constraint!(AnswerSession);
constraint!(SpecGrammarSession);
